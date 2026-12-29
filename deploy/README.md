# Production Deployment Templates (`deploy/`)

Generic systemd service templates for 7×24 unattended operation of `g2m_server` and the zero-HBM `g2m_vision_sidecar` on Intel Gaudi2 HL-225 nodes.

## Files

- `g2m-vision-sidecar.service.example` — Starts the CPU AVX-512 multimodal encoder listening on a local Unix Domain Socket (`/run/g2m/vision.sock`) and loopback health port (`127.0.0.1:8091`).
- `g2m-server.service.example` — Starts the 8-card `DP2×TP4×EP8` interactive OpenAI server (`:8081`) with graceful `/dev/accel` teardown (`--shutdown-timeout-sec 30`, `KillSignal=SIGTERM`).

## Installation

1. Copy and customize all placeholder paths (`WorkingDirectory`, `--weights`, `--ckpt`, `--engram-meta`, `--mme-desc`, `--prefix-disk-dir`, `User`/`Group`) for your host layout:
   ```bash
   sudo cp deploy/g2m-vision-sidecar.service.example /etc/systemd/system/g2m-vision-sidecar.service
   sudo cp deploy/g2m-server.service.example /etc/systemd/system/g2m-server.service
   sudo systemctl daemon-reload
   sudo systemctl enable --now g2m-vision-sidecar g2m-server
   ```
2. Optional NVMe L2 prefix persistence: add `--prefix-disk-dir /var/cache/g2m/prefix_l2 --prefix-disk-max-mb 32768` to `ExecStart`.
3. Optional Bearer API authentication: pass `--api-key` via an environment drop-in (`systemctl edit g2m-server`) or `EnvironmentFile=/etc/g2m/secrets.env` (`chmod 600`), never hardcoded in unit files.

## Observability & Health Checks

- **Structured JSON Health**: `GET http://<host>:8081/health`
  - Reports per-rank `hbm_breakdown.ranks[]` (`synapse_free_bytes`, `code_pool_used_bytes`, `code_pool_evictions`, `kv_pool_utilization`), rolling ITL quantiles (`itl_p50_ms`, `itl_p95_ms`, `itl_p99_ms`, `itl_max_ms`), and non-blocking RoCE NIC health (`roce.roce_uncorrectable_delta`, `roce.roce_degraded`).
- **Prometheus Scrape**: `GET http://<host>:8081/metrics`
  - Scrape interval recommended: `15s`. Alert on `g2m_roce_degraded == 1`, `g2m_roce_uncorrectable_delta > 0`, or `g2m_code_pool_evictions_total > 0`.
- **Graceful Teardown**: `systemctl stop g2m-server` sends `SIGTERM` to the master PID; rank 0 drains HTTP (503 to new callers), broadcasts `CMD_QUIT` to all worker ranks, and unwinds `DirectRuntime` / Synapse cleanly so `hl-smi` returns to `768 MiB, 0%` with zero lingering `/dev/accel` file descriptors.
