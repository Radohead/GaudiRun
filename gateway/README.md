# g2m-gateway

Optional, standalone Rust/Axum asynchronous L7 sidecar gateway, global prefix-aware overflow router, and multi-protocol translator for GaudiRun (v2.1.0).

## Architectural Invariants

- **Zero coupling to inference engine**: independent Cargo workspace, zero `CMakeLists.txt` or `libg2m_*` references, zero Rust↔C++ in-process FFI, `#![forbid(unsafe_code)]`.
- **Direct mode preserved 100%**: `g2m_server` on `:8081`/`:8082` continues working unchanged when `g2m-gateway` is stopped or removed.
- **Zero secrets or private topology in repo**: API keys are loaded strictly from `api_key_env` environment variables (or precomputed `token_sha256` digests) and verified in constant time; `#[serde(deny_unknown_fields)]` rejects inline secrets; enforced by `tools/check_hygiene.py`.
- **Permissive licenses only**: Apache-2.0 / MIT / BSD / ISC / Unicode-3.0 / Zlib (enforced by `deny.toml` and `tools/check_licenses.py`).

## Core Capabilities

- **Progress-Aware Streaming Timeouts (`src/config.rs`, `src/proxy.rs`)**: decouples prefill TTFT timeout (`ttft_timeout_ms`, default `300s`) from per-token streaming stall timeout (`stream_idle_timeout_ms`, default `120s`, reset strictly on substantive SSE `data:` progress—never masked by `: keepalive` comments), eliminating fixed 60s HTTP read-timeout disconnects on long prefills and long generations.
- **Pre-Admission Backpressure, Auth & Headers (`src/scheduler.rs`, `src/auth.rs`)**: sub-millisecond global concurrency gate (`429 + Retry-After: 1`), 3-level DRR queue (`Express`/`Interactive`/`Batch`) with anti-starvation aging, constant-time SHA-256 verification for both `Authorization: Bearer` and `x-api-key`, Fail-Closed `X-G2M-Tenant` isolation, `X-Request-Id` generation/sanitization, and `Cache-Control: no-cache` + `X-Accel-Buffering: no` on all SSE endpoints.
- **v2.1 Backend Telemetry & Readiness Aggregation (`src/discovery.rs`, `src/aggregator.rs`)**: normalizes DSV4.1 (v2.0/v2.1), Mistral 5 (`ServingEngine`), and non-G2M backends—consuming `effective_manifest`, `dp_skew_ratio`, `slowpath_alerts`, `/ready`, and per-rank max `kv_pool_utilization`—and exposes unified `/health`, `/ready`, `/v1/models`, and `/metrics`.
- **Pure-Function Prefix-Aware + KV≥90% Overflow Routing (`src/routing_policy.rs`, `src/prefix_index.rs`)**:
  - Zero-IO control plane verified by a 2,304-cell exhaustive truth table (red-first defect-injected) and a 10,000-request deterministic chaos simulator.
  - Probes `GET /v1/radix_digest` (see [`docs/radix_digest_contract.md`](docs/radix_digest_contract.md)); on `404` (legacy engines) or staleness, explicitly falls back to the local bounded LRU prefix table with paired Prometheus metrics (`g2m_gw_prefix_lookup_mode_total`), `X-G2M-Prefix-Source: local_lru_fallback`, and `/health` `gateway_alerts` (zero silent fallback).
  - Unconditionally overflows away from affinity targets with `kv_pool_utilization >= 0.90`, `/ready != 200`, `draining`/`stalled`, or saturated concurrency/queue, recording `gateway_route_overflow_total{reason,from_backend,to_backend}` and applying bidirectional anti-oscillation cooldown on soft spills.
- **Anthropic Messages (`/v1/messages`) & OpenAI Responses (`/v1/responses`) (`src/protocol/`)**:
  - Bidirectional lossless non-streaming and byte-safe UTF-8 SSE translation (`thinking`/`reasoning_content`, `text`, parallel `tool_calls`/`tool_use`/`function_call`, `tool_result`/`function_call_output`, `usage`, `stop_reason`, and native protocol error envelopes).
  - Fail-closed validation on malformed payloads (`400`) and immediate client-disconnect cancellation propagation (dropping upstream stream & releasing backend slots + RAII gateway guards).

## Quickstart & Verification

```powershell
cargo test
cargo clippy --all-targets -- -D warnings
python tools/check_licenses.py
python tools/check_hygiene.py --self-test
python tools/check_hygiene.py
cargo build --release
python tools/shadow_smoke.py --mode mock
```

## Shadow-Port (`:8090`) Read-Only Verification & Rollback Plan

1. Copy `config/gateway.example.toml` to `config/gateway.local.toml` (git-ignored), point `[[backends]]` at your untouched inference server(s), and keep `listen_addr = "127.0.0.1:8090"`.
2. Run the one-click read-only shadow smoke harness (does not modify or restart upstream `:8081`):
   ```powershell
   python tools/shadow_smoke.py --mode live --upstream-url http://127.0.0.1:8081 --port 8090 --model deepseek-v4.1-flash
   ```
3. Or start the sidecar directly:
   ```powershell
   .\target\release\g2m-gateway.exe --config .\config\gateway.local.toml
   ```
   Then inspect `GET /ready`, `GET /health`, `GET /v1/models`, and `GET /metrics`.
4. **Rollback**: stop `g2m-gateway` and point clients back to `:8081`/`:8082` immediately—zero state or binary changes are made on `g2m_server`.
