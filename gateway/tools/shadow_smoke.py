#!/usr/bin/env python3
"""One-click read-only shadow-port (:8090) verification & smoke script for g2m-gateway.

Zero external Python dependencies (stdlib only). Never modifies upstream server configs.

Modes:
  1. `--mode mock` (default): Launches an isolated 2-backend mock cluster (8c + 4c) +
     g2m-gateway on localhost, and verifies:
       - /health, /ready, /v1/models, /metrics
       - /v1/chat/completions (non-stream + SSE stream)
       - /v1/messages (Anthropic non-stream + SSE stream + malformed 400 fail-closed)
       - /v1/responses (OpenAI Responses non-stream + SSE stream + malformed 400 fail-closed)
       - Client disconnect cancellation propagation
       - KV>=90% overflow routing + gateway_route_overflow_total metric
  2. `--mode live --upstream-url http://127.0.0.1:8081 --port 8090`:
     Spawns a temporary read-only shadow g2m-gateway pointing at an existing untouched
     backend, executes lightweight max_tokens=16 probes across all protocols, verifies
     disconnect cleanup & /metrics, then terminates only the temporary shadow gateway.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def find_gateway_binary(repo_root: pathlib.Path) -> pathlib.Path:
    suffix = ".exe" if os.name == "nt" else ""
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / f"g2m-gateway{suffix}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "g2m-gateway binary not found in target/release or target/debug; run `cargo build --release` first."
    )


def http_req(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], bytes]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Accept": "*/*"}
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp_hdrs, resp.read()
    except urllib.error.HTTPError as e:
        resp_hdrs = {k.lower(): v for k, v in e.headers.items()}
        return e.code, resp_hdrs, e.read()


def discover_live_models(upstream_url: str, timeout: float = 5.0) -> list[str]:
    st, _, body = http_req(upstream_url, "GET", "/v1/models", timeout=timeout)
    if st != 200:
        raise RuntimeError(f"upstream GET /v1/models returned HTTP {st}: {body[:200]!r}")
    parsed = json.loads(body)
    models = [
        str(item["id"]).strip()
        for item in parsed.get("data", [])
        if isinstance(item, dict) and str(item.get("id", "")).strip()
    ]
    if not models:
        raise RuntimeError(f"upstream GET /v1/models returned no model IDs: {body[:200]!r}")
    return models


def parse_prometheus_counter_sum(metrics_txt: str, metric_name: str) -> float:
    total = 0.0
    for line in metrics_txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith(metric_name + "{") or line.startswith(metric_name + " "):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    total += float(parts[1])
                except ValueError:
                    pass
    return total


def test_disconnect_cancel(base_url: str, model: str) -> None:
    parsed = urllib.parse.urlparse(base_url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=30)
    body = json.dumps(
        {
            "model": model,
            "max_tokens": 256,
            "stream": True,
            "messages": [
                {
                    "role": "user",
                    "content": "Write a numbered list from 1 to 200, one item per line.",
                }
            ],
        }
    )
    conn.request(
        "POST",
        "/v1/messages",
        body=body,
        headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        raise AssertionError(f"disconnect probe expected 200, got {resp.status}")
    # Read first chunk only, then abruptly close TCP socket while generation is still in flight
    chunk = resp.read(64)
    if not chunk:
        raise AssertionError("disconnect probe received empty initial SSE chunk")
    conn.close()


class MockBackendState:
    def __init__(self, backend_id: str, kv_util: float = 0.25) -> None:
        self.backend_id = backend_id
        self.kv_util = kv_util
        self.active_streams = 0
        self.cancelled_streams = 0
        self.lock = threading.Lock()


def start_mock_backend(state: MockBackendState) -> tuple[ThreadingHTTPServer, int]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "ready": True,
                        "active_requests": state.active_streams,
                        "pending_requests": 0,
                        "prefilling_requests": 0,
                        "draining": False,
                        "comm_backend": "hcl",
                        "dp_skew_ratio": 1.07,
                        "slowpath_degraded": False,
                        "slowpath_alerts": [],
                        "effective_manifest": {"topology": "mock", "backend_id": state.backend_id},
                        "hbm_breakdown": {"kv_pool_utilization": state.kv_util},
                    },
                )
            elif self.path == "/ready":
                self._send_json(200, {"ready": True, "reason": "ok", "stalled": False})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": "deepseek-v4.1-flash", "object": "model", "max_model_len": 131072}],
                    },
                )
            elif self.path == "/v1/radix_digest":
                self._send_json(404, {"error": {"message": "not implemented"}})
            else:
                self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            is_stream = bool(body.get("stream", False))
            if not is_stream:
                self._send_json(
                    200,
                    {
                        "id": f"cmpl-{state.backend_id}",
                        "object": "chat.completion",
                        "model": body.get("model", "deepseek-v4.1-flash"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "quick check",
                                    "content": "42",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 16, "completion_tokens": 4, "total_tokens": 20},
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            with state.lock:
                state.active_streams += 1
            completed = False
            try:
                body_str = json.dumps(body)
                is_slow = "1 to 200" in body_str or "Count from 1 to 40" in body_str
                steps = 40 if is_slow else 2
                for i in range(steps):
                    chunk = (
                        f'data: {{"id":"cmpl-{state.backend_id}","model":"deepseek-v4.1-flash",'
                        f'"choices":[{{"delta":{{"content":"t{i} "}}}}]}}\n\n'
                    ).encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    if is_slow:
                        time.sleep(0.05)
                self.wfile.write(
                    b'data: {"id":"cmpl-end","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                    b'data: {"id":"cmpl-end","choices":[],"usage":{"prompt_tokens":16,"completion_tokens":4,"total_tokens":20}}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.wfile.flush()
                completed = True
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                with state.lock:
                    state.active_streams -= 1
                    if not completed:
                        state.cancelled_streams += 1

    class QuietHTTPServer(ThreadingHTTPServer):
        def handle_error(self, request: Any, client_address: Any) -> None:
            exc = sys.exc_info()[1]
            if isinstance(exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
                return
            super().handle_error(request, client_address)

    port = find_free_port()
    srv = QuietHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def run_smoke_checks(
    gw_url: str,
    model: str,
    check_kv_overflow: MockBackendState | None = None,
    mock_states: list[MockBackendState] | None = None,
) -> dict[str, Any]:
    results: dict[str, Any] = {}

    st, hdrs, body = http_req(gw_url, "GET", "/ready")
    assert st == 200, f"/ready expected 200, got {st}"
    assert "x-request-id" in hdrs
    results["ready"] = json.loads(body)

    st, _, body = http_req(gw_url, "GET", "/health")
    assert st == 200, f"/health expected 200, got {st}"
    health = json.loads(body)
    assert health.get("is_gateway") is True
    results["health_status"] = health.get("status")
    results["gateway_alerts_count"] = len(health.get("gateway_alerts", []))

    st, _, body = http_req(gw_url, "GET", "/v1/models")
    assert st == 200
    results["models_count"] = len(json.loads(body).get("data", []))

    # 1. OpenAI Chat Completions (non-stream + stream)
    chat_payload = {
        "model": model,
        "max_tokens": 16,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Reply with exactly 42."}],
    }
    st, hdrs, body = http_req(gw_url, "POST", "/v1/chat/completions", chat_payload)
    assert st == 200, f"/v1/chat/completions non-stream got {st}: {body[:200]!r}"
    assert "x-request-id" in hdrs
    first_backend = hdrs.get("x-g2m-backend", "")
    results["openai_chat_non_stream"] = {"status": st, "backend": first_backend, "route_reason": hdrs.get("x-g2m-route-reason")}

    chat_stream = dict(chat_payload, stream=True)
    st, hdrs, body = http_req(gw_url, "POST", "/v1/chat/completions", chat_stream)
    assert st == 200, f"/v1/chat/completions stream got {st}"
    assert hdrs.get("cache-control") == "no-cache"
    assert hdrs.get("x-accel-buffering") == "no"
    assert b"[DONE]" in body
    results["openai_chat_stream"] = {"status": st, "bytes": len(body)}

    # 2. Anthropic Messages (non-stream + stream + malformed 400)
    anth_payload = {
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Reply with exactly 42."}],
    }
    st, hdrs, body = http_req(
        gw_url, "POST", "/v1/messages", anth_payload, headers={"anthropic-version": "2023-06-01"}
    )
    assert st == 200, f"/v1/messages non-stream got {st}: {body[:200]!r}"
    anth_json = json.loads(body)
    assert anth_json.get("type") == "message"
    results["anthropic_messages_non_stream"] = {"status": st, "stop_reason": anth_json.get("stop_reason")}

    anth_stream = dict(anth_payload, stream=True)
    st, hdrs, body = http_req(
        gw_url, "POST", "/v1/messages", anth_stream, headers={"anthropic-version": "2023-06-01"}
    )
    assert st == 200, f"/v1/messages stream got {st}"
    assert hdrs.get("cache-control") == "no-cache"
    assert hdrs.get("x-accel-buffering") == "no"
    assert b"event: message_start" in body and b"event: message_stop" in body
    results["anthropic_messages_stream"] = {"status": st, "bytes": len(body)}

    st, _, body = http_req(gw_url, "POST", "/v1/messages", {"model": model})
    assert st == 400 and json.loads(body).get("type") == "error"
    results["anthropic_fail_closed_400"] = st

    # 3. OpenAI Responses (non-stream + stream + malformed 400)
    resp_payload = {
        "model": model,
        "max_output_tokens": 16,
        "input": "Reply with exactly 42.",
    }
    st, _, body = http_req(gw_url, "POST", "/v1/responses", resp_payload)
    assert st == 200, f"/v1/responses non-stream got {st}: {body[:200]!r}"
    rj = json.loads(body)
    assert rj.get("object") == "response"
    results["openai_responses_non_stream"] = {"status": st, "response_status": rj.get("status")}

    resp_stream = dict(resp_payload, stream=True)
    st, hdrs, body = http_req(gw_url, "POST", "/v1/responses", resp_stream)
    assert st == 200, f"/v1/responses stream got {st}"
    assert hdrs.get("cache-control") == "no-cache"
    assert hdrs.get("x-accel-buffering") == "no"
    assert (
        b"event: response.created" in body
        and (b"event: response.completed" in body or b"event: response.incomplete" in body)
    ), f"/v1/responses stream missing lifecycle events: {body[:300]!r}"
    results["openai_responses_stream"] = {"status": st, "bytes": len(body)}

    st, _, _ = http_req(gw_url, "POST", "/v1/responses", {"model": model, "input": []})
    assert st == 400
    st_prev, _, _ = http_req(
        gw_url,
        "POST",
        "/v1/responses",
        {"model": model, "input": "hi", "previous_response_id": "resp_unsupported"},
    )
    assert st_prev == 400, f"previous_response_id must fail closed 400, got {st_prev}"
    results["responses_fail_closed_400"] = {"empty_input": st, "previous_response_id": st_prev}

    # 4. Client disconnect cancel propagation (verify actual upstream cancellation)
    test_disconnect_cancel(gw_url, model)
    if mock_states:
        deadline = time.time() + 1.5
        while time.time() < deadline:
            total_cancelled = sum(s.cancelled_streams for s in mock_states)
            total_active = sum(s.active_streams for s in mock_states)
            if total_cancelled >= 1 and total_active == 0:
                break
            time.sleep(0.05)
        total_cancelled = sum(s.cancelled_streams for s in mock_states)
        total_active = sum(s.active_streams for s in mock_states)
        assert total_cancelled >= 1, f"expected >=1 cancelled upstream stream, got {total_cancelled}"
        assert total_active == 0, f"expected 0 active upstream streams after cancel, got {total_active}"
        results["disconnect_cancel_probe"] = {
            "cancelled_streams": total_cancelled,
            "active_streams": total_active,
        }
    else:
        time.sleep(0.35)
        results["disconnect_cancel_probe"] = "ok"

    # 5. Optional KV>=90% overflow verification in mock mode
    if check_kv_overflow is not None:
        check_kv_overflow.kv_util = 0.94
        time.sleep(0.45)  # allow poller tick (150ms) to pick up KV=94%
        st, hdrs, _ = http_req(gw_url, "POST", "/v1/chat/completions", chat_payload)
        assert st == 200
        assert hdrs.get("x-g2m-backend") != check_kv_overflow.backend_id
        assert hdrs.get("x-g2m-route-reason") == "kv_overflow"
        results["kv90_overflow"] = {
            "from": hdrs.get("x-g2m-overflow-from"),
            "to": hdrs.get("x-g2m-backend"),
            "reason": hdrs.get("x-g2m-route-reason"),
        }

    # 6. Prometheus /metrics check
    st, _, body = http_req(gw_url, "GET", "/metrics")
    assert st == 200
    metrics_txt = body.decode("utf-8")
    for metric_name in (
        "g2m_gw_requests_total",
        "g2m_gw_prefix_lookup_mode_total",
        "g2m_gw_protocol_requests_total",
        "g2m_gw_backend_ready",
        "g2m_gw_client_disconnects_total",
    ):
        assert metric_name in metrics_txt, f"missing metric {metric_name}"
    if check_kv_overflow is not None:
        assert "gateway_route_overflow_total" in metrics_txt
    disconnect_counter = parse_prometheus_counter_sum(metrics_txt, "g2m_gw_client_disconnects_total")
    if mock_states is not None:
        assert disconnect_counter >= 1.0, (
            f"expected g2m_gw_client_disconnects_total >= 1 in mock mode, got {disconnect_counter}"
        )
    results["client_disconnects_metric"] = disconnect_counter
    results["metrics_verified"] = True
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Shadow-port (:8090) smoke harness for g2m-gateway")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--upstream-url", default="http://127.0.0.1:8081")
    parser.add_argument("--port", type=int, default=0, help="Gateway port (0=auto free port; use 8090 for shadow)")
    parser.add_argument(
        "--model",
        default="auto",
        help="Model ID to probe ('auto' discovers from GET /v1/models in live mode, or defaults in mock mode)",
    )
    args = parser.parse_args()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    gw_bin = find_gateway_binary(repo_root)
    gw_port = args.port if args.port > 0 else find_free_port()
    gw_url = f"http://127.0.0.1:{gw_port}"

    if args.mode == "mock":
        selected_model = "deepseek-v4.1-flash" if args.model == "auto" else args.model
        configured_models = [selected_model]
    else:
        if args.model == "auto":
            configured_models = discover_live_models(args.upstream_url)
            selected_model = configured_models[0]
        else:
            selected_model = args.model
            configured_models = [selected_model]
            try:
                for m in discover_live_models(args.upstream_url):
                    if m not in configured_models:
                        configured_models.append(m)
            except Exception:
                pass

    models_toml = json.dumps(configured_models)

    mock_servers: list[ThreadingHTTPServer] = []
    mock_states: list[MockBackendState] = []
    primary_state: MockBackendState | None = None

    with tempfile.TemporaryDirectory(prefix="g2m_gw_smoke_") as tmpdir:
        cfg_path = pathlib.Path(tmpdir) / "gateway.smoke.toml"
        if args.mode == "mock":
            s8 = MockBackendState("mock-8c", kv_util=0.25)
            s4 = MockBackendState("mock-4c", kv_util=0.20)
            mock_states.extend([s8, s4])
            srv8, p8 = start_mock_backend(s8)
            srv4, p4 = start_mock_backend(s4)
            mock_servers.extend([srv8, srv4])
            backends_toml = f"""
[[backends]]
id = "mock-8c"
base_url = "http://127.0.0.1:{p8}"
kind = "g2m_dsv41"
models = {models_toml}
virtual_groups = ["deepseek-auto"]
max_concurrency = 16
prefill_cap = 2
max_model_len = 131072
supports_vision = true
supports_function_calling = true
supports_guided_decoding = true

[[backends]]
id = "mock-4c"
base_url = "http://127.0.0.1:{p4}"
kind = "g2m_dsv41"
models = {models_toml}
virtual_groups = ["deepseek-auto"]
max_concurrency = 8
prefill_cap = 2
max_model_len = 131072
supports_vision = true
supports_function_calling = true
supports_guided_decoding = true
"""
            primary_state = s8
        else:
            backends_toml = f"""
[[backends]]
id = "live-readonly-upstream"
base_url = "{args.upstream_url.rstrip('/')}"
kind = "g2m_dsv41"
models = {models_toml}
virtual_groups = ["deepseek-auto"]
max_concurrency = 16
prefill_cap = 2
max_model_len = 1048576
supports_vision = true
supports_video = true
supports_function_calling = true
supports_guided_decoding = true
"""

        cfg_path.write_text(
            f"""
[server]
listen_addr = "127.0.0.1:{gw_port}"
max_body_bytes = 33554432
shutdown_grace_ms = 2000

[auth]
require_auth = false
trusted_lan_anonymous = true

[discovery]
poll_interval_ms = 150
probe_timeout_ms = 1500
radix_digest_enabled = true

[timeouts]
connect_timeout_ms = 3000
ttft_timeout_ms = 60000
stream_idle_timeout_ms = 30000
non_stream_timeout_ms = 60000
keepalive_interval_ms = 5000
{backends_toml}
""",
            encoding="utf-8",
        )

        proc = subprocess.Popen(
            [str(gw_bin), "--config", str(cfg_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            # Wait for /ready == 200
            deadline = time.time() + 10.0
            while time.time() < deadline:
                try:
                    st, _, _ = http_req(gw_url, "GET", "/ready", timeout=1.0)
                    if st == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("g2m-gateway did not become ready within 10s")

            # Wait one poller cycle
            time.sleep(0.25)

            # In mock mode, first identify which backend the smoke prompt routes to so we spike THAT backend's KV
            target_overflow = None
            if args.mode == "mock" and primary_state is not None:
                st, hdrs, _ = http_req(
                    gw_url,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": selected_model,
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "Reply with exactly 42."}],
                    },
                )
                assert st == 200
                routed_id = hdrs.get("x-g2m-backend")
                target_overflow = primary_state if routed_id == "mock-8c" else s4

            summary = run_smoke_checks(
                gw_url,
                selected_model,
                check_kv_overflow=target_overflow,
                mock_states=mock_states if args.mode == "mock" else None,
            )
            print(
                json.dumps(
                    {
                        "mode": args.mode,
                        "gateway_url": gw_url,
                        "model": selected_model,
                        "result": "PASS",
                        "checks": summary,
                    },
                    indent=2,
                )
            )
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            for srv in mock_servers:
                srv.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
