#!/usr/bin/env python3
"""Production Coding-Agent Profile Replay & Fast-Path Hit-Rate Hard Gate (W3.5 P2).

Permanent pre-release hard gate verifying realistic multi-stream coding-agent
workloads rather than synthetic single-stream greedy (T=0) probes alone:
  - >=95% requests with JSON-Schema `tools` + `enable_thinking=true`
  - Stochastic sampling T in [0.8, 1.0], top_p = 1.0
  - Mixed short (<64K) and long (64K-256K) prompts + shared-prefix concurrent burst
  - 4-8 concurrent streams with ~20% mid-flight client aborts

Exit codes (non-zero on ANY violation):
  0 : All software and hardware assertions PASS
  1 : [SW-FAIL] One or more software fast-path, leak, schema, or latency assertions FAILED
  2 : [HW-WARN] All software assertions PASSED, but RoCE physical NIC reported uncorrectable errors
      (NEVER silently passed; distinct from [SW-FAIL])

Pure Python standard library (zero third-party dependencies).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import socket
import sys
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from typing import Any


EXIT_PASS = 0
EXIT_SW_FAIL = 1
EXIT_HW_WARN = 2

DEFAULT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of a repository source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative repository file path"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact target snippet in a source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a build or test command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "integer", "minimum": 1, "maximum": 600},
                },
                "required": ["command"],
            },
        },
    },
]


@dataclass
class GateThresholds:
    min_guided_fast_accept_rate: float = 0.90
    max_short_qwait_p95_ms: float = 5000.0
    max_code_pool_ratio: float = 0.92
    max_ttft_blindspot_ms: float = 5.0
    require_shared_idx: bool = True
    require_tool_profile_pct: float = 0.95
    allow_hw_roce_warn: bool = False


@dataclass
class RequestRecord:
    req_id: str
    phase: str
    is_short: bool
    has_tools: bool
    temperature: float
    planned_abort: bool = False
    aborted: bool = False
    ok: bool = False
    error: str = ""
    http_status: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    tool_calls_count: int = 0
    tool_calls_valid: bool = True
    client_ttft_ms: float = 0.0
    client_wall_ms: float = 0.0
    timing_present: bool = False
    ttft_ms: float = 0.0
    queue_wait_ms: float = 0.0
    restore_ms: float = 0.0
    stage_upload_ms: float = 0.0
    tail_prefill_ms: float = 0.0
    post_restore_gap_ms: float = 0.0


@dataclass
class AssertionResult:
    name: str
    status: str  # "PASS", "SW-FAIL", "HW-WARN", "SKIP"
    measured: str
    threshold: str
    detail: str = ""


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return float(s[idx])


def _get_nested(d: dict[str, Any], *keys: str, default: Any = 0) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def evaluate_gate(
    health_before: dict[str, Any],
    health_after: dict[str, Any],
    records: list[RequestRecord],
    thr: GateThresholds,
) -> tuple[int, list[AssertionResult], dict[str, Any]]:
    results: list[AssertionResult] = []
    sw_failed = False
    hw_warned = False

    completed = [r for r in records if not r.planned_abort]
    aborted_reqs = [r for r in records if r.planned_abort]
    http_errors = [r for r in completed if not r.ok]

    # 0. Workload profile sanity (>=95% tools + zero HTTP errors on non-aborted requests)
    tools_cnt = sum(1 for r in records if r.has_tools)
    tools_ratio = (tools_cnt / len(records)) if records else 0.0
    if not records or tools_ratio < thr.require_tool_profile_pct or http_errors:
        sw_failed = True
        results.append(
            AssertionResult(
                name="workload_completion_and_profile",
                status="SW-FAIL",
                measured=f"ok={len(completed) - len(http_errors)}/{len(completed)}, aborts={len(aborted_reqs)}, tools={tools_ratio * 100:.1f}%",
                threshold=f"0 errors, tools>={thr.require_tool_profile_pct * 100:.0f}%",
                detail="; ".join(f"{r.req_id}:{r.error}" for r in http_errors[:5]),
            )
        )
    else:
        results.append(
            AssertionResult(
                name="workload_completion_and_profile",
                status="PASS",
                measured=f"ok={len(completed)}/{len(completed)}, aborts={len(aborted_reqs)}, tools={tools_ratio * 100:.1f}%",
                threshold=f"0 errors, tools>={thr.require_tool_profile_pct * 100:.0f}%",
            )
        )

    # 1. Guided fast-accept rate (>90%) + 100% valid tool_calls JSON
    g_steps_b = int(health_before.get("guided_steps_total", 0))
    g_steps_a = int(health_after.get("guided_steps_total", 0))
    g_fast_b = int(health_before.get("guided_fast_accepts_total", 0))
    g_fast_a = int(health_after.get("guided_fast_accepts_total", 0))
    g_steps_d = max(0, g_steps_a - g_steps_b)
    g_fast_d = max(0, g_fast_a - g_fast_b)
    g_rate = (g_fast_d / g_steps_d) if g_steps_d > 0 else 0.0
    tc_reqs = [r for r in completed if r.ok and r.has_tools]
    tc_bad = [r for r in tc_reqs if not r.tool_calls_valid]
    tc_emitted = sum(r.tool_calls_count for r in tc_reqs)
    guided_ok = (g_steps_d > 0) and (g_rate > thr.min_guided_fast_accept_rate) and (len(tc_bad) == 0)
    if not guided_ok:
        sw_failed = True
    results.append(
        AssertionResult(
            name="guided_fast_accept_and_json",
            status="PASS" if guided_ok else "SW-FAIL",
            measured=f"fast_accept={g_rate * 100:.2f}% ({g_fast_d}/{g_steps_d}), valid_tc={len(tc_reqs) - len(tc_bad)}/{len(tc_reqs)} (calls={tc_emitted})",
            threshold=f"fast_accept>{thr.min_guided_fast_accept_rate * 100:.0f}%, 100% valid JSON",
            detail=("" if guided_ok else f"bad_tool_json={[r.req_id for r in tc_bad]}"),
        )
    )

    # 2. Engram zero-syscall residency whenever mlock/keeper locked & resident_ratio >= 0.99
    eng_b = health_before.get("engram") if isinstance(health_before.get("engram"), dict) else {}
    eng_a = health_after.get("engram") if isinstance(health_after.get("engram"), dict) else {}
    rmode = str(eng_a.get("residency_mode", "off"))
    rready = bool(eng_a.get("residency_ready", False))
    keeper = bool(eng_a.get("keeper_detected", False))
    rratio = float(eng_a.get("resident_ratio", 0.0))
    locked_res = rready and (keeper or rmode in ("mlock", "mlock-strict")) and (rratio >= 0.99)
    io_engine = str(eng_a.get("io_engine", ""))
    sh_l1 = bool(eng_a.get("shard_resident_l1", False))
    sh_l14 = bool(eng_a.get("shard_resident_l14", False))
    io_reads_d = max(0, int(eng_a.get("io_reads", 0)) - int(eng_b.get("io_reads", 0)))
    if locked_res:
        eng_ok = (io_engine != "pread") and (io_reads_d == 0) and sh_l1 and sh_l14
        if not eng_ok:
            sw_failed = True
        results.append(
            AssertionResult(
                name="engram_zero_syscall_residency",
                status="PASS" if eng_ok else "SW-FAIL",
                measured=f"mode={rmode}, ratio={rratio:.3f}, io_engine={io_engine}, shards=[{int(sh_l1)},{int(sh_l14)}], io_reads_delta={io_reads_d}",
                threshold="io_engine!=pread, shards=[1,1], io_reads_delta==0",
            )
        )
    else:
        results.append(
            AssertionResult(
                name="engram_zero_syscall_residency",
                status="SKIP",
                measured=f"mode={rmode}, ready={rready}, ratio={rratio:.3f}",
                threshold="applies when mlock/keeper & ratio>=0.99",
            )
        )

    # 3. Short-request (<64K) anti-starvation under mixed short+long load
    short_ok_reqs = [r for r in completed if r.ok and r.is_short and r.phase == "mixed_short_long"]
    if not short_ok_reqs:
        short_ok_reqs = [r for r in completed if r.ok and r.is_short]
    qwaits = [r.queue_wait_ms for r in short_ok_reqs]
    qw_p50 = percentile(qwaits, 50.0)
    qw_p95 = percentile(qwaits, 95.0)
    qw_max = max(qwaits) if qwaits else 0.0
    short_ok = (len(short_ok_reqs) > 0) and (qw_p95 <= thr.max_short_qwait_p95_ms)
    if not short_ok:
        sw_failed = True
    results.append(
        AssertionResult(
            name="short_request_anti_starvation",
            status="PASS" if short_ok else "SW-FAIL",
            measured=f"n={len(short_ok_reqs)}, qwait_p50={qw_p50:.1f}ms, p95={qw_p95:.1f}ms, max={qw_max:.1f}ms",
            threshold=f"qwait_p95<={thr.max_short_qwait_p95_ms:.0f}ms",
        )
    )

    # 4. Shared-page Indexer batching on shared-prefix concurrent workload
    cow_d = max(0, int(health_after.get("kv_pool_cow_shares", 0)) - int(health_before.get("kv_pool_cow_shares", 0)))
    sh_batched_d = max(
        0,
        int(health_after.get("shared_idx_batched_pages", 0)) - int(health_before.get("shared_idx_batched_pages", 0)),
    )
    sh_single_d = max(
        0,
        int(health_after.get("shared_idx_single_pages", 0)) - int(health_before.get("shared_idx_single_pages", 0)),
    )
    if thr.require_shared_idx:
        sh_ok = sh_batched_d > 0
        if not sh_ok:
            sw_failed = True
        results.append(
            AssertionResult(
                name="shared_idx_batching",
                status="PASS" if sh_ok else "SW-FAIL",
                measured=f"batched_pages_delta={sh_batched_d}, cow_shares_delta={cow_d}, single_pages_delta={sh_single_d}",
                threshold="shared_idx_batched_pages_delta>0",
            )
        )
    else:
        results.append(
            AssertionResult(
                name="shared_idx_batching",
                status="SKIP",
                measured=f"batched_pages_delta={sh_batched_d}, cow_shares_delta={cow_d}",
                threshold="explicitly skipped via --skip-shared-idx",
            )
        )

    # 5. SCAL code_pool safety (<92% cap, evictions==0, fb128_degraded_f2==false)
    cp_used = int(_get_nested(health_after, "hbm_breakdown", "code_pool_used_bytes", default=0))
    cp_cap = int(_get_nested(health_after, "hbm_breakdown", "code_pool_cap_bytes", default=0))
    cp_ev = int(
        _get_nested(
            health_after,
            "hbm_breakdown",
            "code_pool_evictions",
            default=health_after.get("code_pool_evictions_total", 0),
        )
    )
    cp_f2 = bool(health_after.get("code_pool_fb128_degraded_f2", False))
    cp_ratio = (cp_used / cp_cap) if cp_cap > 0 else 1.0
    cp_ok = (cp_cap > 0) and (cp_ratio < thr.max_code_pool_ratio) and (cp_ev == 0) and (not cp_f2)
    if not cp_ok:
        sw_failed = True
    results.append(
        AssertionResult(
            name="code_pool_safety",
            status="PASS" if cp_ok else "SW-FAIL",
            measured=f"used={cp_used / (1 << 20):.2f}/{cp_cap / (1 << 20):.2f} MiB ({cp_ratio * 100:.1f}%), ev={cp_ev}, fb128_f2={cp_f2}",
            threshold=f"ratio<{thr.max_code_pool_ratio * 100:.0f}%, ev==0, fb128_f2==false",
        )
    )

    # 6. Zero-blind-spot TTFT observability in usage.prompt_cache_timing
    ok_completed = [r for r in completed if r.ok]
    missing_timing = [r.req_id for r in ok_completed if not r.timing_present]
    diffs = []
    for r in ok_completed:
        if r.timing_present:
            parts_sum = r.queue_wait_ms + r.restore_ms + r.stage_upload_ms + r.tail_prefill_ms + r.post_restore_gap_ms
            ref_ttft = r.ttft_ms if r.ttft_ms > 0.0 else r.client_ttft_ms
            diffs.append(abs(ref_ttft - parts_sum))
    max_diff = max(diffs) if diffs else 0.0
    ttft_ok = (len(ok_completed) > 0) and (len(missing_timing) == 0) and (max_diff <= thr.max_ttft_blindspot_ms)
    if not ttft_ok:
        sw_failed = True
    results.append(
        AssertionResult(
            name="ttft_zero_blindspot",
            status="PASS" if ttft_ok else "SW-FAIL",
            measured=f"timing_present={len(ok_completed) - len(missing_timing)}/{len(ok_completed)}, max_abs_diff={max_diff:.2f}ms",
            threshold=f"100% present, max_abs_diff<={thr.max_ttft_blindspot_ms:.1f}ms",
            detail=("" if not missing_timing else f"missing={missing_timing[:5]}"),
        )
    )

    # 7. Post-drain zero leaks & zero software slow-path alerts
    active_reqs = int(health_after.get("active_requests", 0))
    pending_reqs = int(health_after.get("pending_requests", 0))
    leases = int(health_after.get("prefix_active_leases", 0))
    leased_blocks = int(health_after.get("prefix_leased_blocks", 0))
    pins = int(health_after.get("prefix_active_pins", 0))
    parked = int(health_after.get("parked_slots", 0))
    alerts_raw = health_after.get("slowpath_alerts", [])
    alerts = [str(a) for a in alerts_raw] if isinstance(alerts_raw, list) else []
    sw_alerts = [a for a in alerts if a != "roce_degraded"]
    hw_alerts = [a for a in alerts if a == "roce_degraded"]
    sp_degraded = bool(health_after.get("slowpath_degraded", len(alerts) > 0))
    drain_sw_ok = (
        active_reqs == 0
        and pending_reqs == 0
        and leases == 0
        and leased_blocks == 0
        and pins == 0
        and len(sw_alerts) == 0
    )
    if not drain_sw_ok:
        sw_failed = True
    results.append(
        AssertionResult(
            name="post_drain_zero_leaks_and_sw_alerts",
            status="PASS" if drain_sw_ok else "SW-FAIL",
            measured=(
                f"active={active_reqs}, pending={pending_reqs}, parked={parked}, "
                f"leases={leases}, leased_blocks={leased_blocks}, pins={pins}, "
                f"sw_alerts={sw_alerts}, slowpath_degraded={sp_degraded}"
            ),
            threshold="active=0, pending=0, leases=0, leased_blocks=0, pins=0, sw_alerts=[]",
        )
    )

    # 8. RoCE hardware integrity (distinct [HW-WARN] vs [SW-FAIL]; NEVER silently pass!)
    roce_b = int(health_before.get("roce_uncorrectable_delta", _get_nested(health_before, "roce", "roce_uncorrectable_delta", default=0)))
    roce_a = int(health_after.get("roce_uncorrectable_delta", _get_nested(health_after, "roce", "roce_uncorrectable_delta", default=0)))
    roce_window_d = max(0, roce_a - roce_b)
    roce_deg = bool(health_after.get("roce_degraded", _get_nested(health_after, "roce", "roce_degraded", default=False)))
    roce_clean = (roce_window_d == 0) and (roce_a == 0) and (not roce_deg) and (len(hw_alerts) == 0)
    if not roce_clean:
        hw_warned = True
    results.append(
        AssertionResult(
            name="roce_hardware_integrity",
            status="PASS" if roce_clean else "HW-WARN",
            measured=f"window_uncorrectable_delta={roce_window_d}, server_uncorrectable_delta={roce_a}, roce_degraded={roce_deg}",
            threshold="roce_uncorrectable_delta==0 (physical NIC check)",
            detail=("" if roce_clean else "Physical RoCE NIC port incremented uncorrectable errors during/before run"),
        )
    )

    if sw_failed:
        exit_code = EXIT_SW_FAIL
    elif hw_warned and not thr.allow_hw_roce_warn:
        exit_code = EXIT_HW_WARN
    else:
        exit_code = EXIT_PASS

    summary = {
        "exit_code": exit_code,
        "verdict": "SW-FAIL" if sw_failed else ("HW-WARN" if hw_warned else "PASS"),
        "sw_failed": sw_failed,
        "hw_warned": hw_warned,
        "guided_fast_accept_rate": g_rate,
        "guided_steps_delta": g_steps_d,
        "guided_fast_accepts_delta": g_fast_d,
        "engram_io_reads_delta": io_reads_d,
        "short_qwait_p50_ms": qw_p50,
        "short_qwait_p95_ms": qw_p95,
        "short_qwait_max_ms": qw_max,
        "shared_idx_batched_pages_delta": sh_batched_d,
        "kv_pool_cow_shares_delta": cow_d,
        "code_pool_ratio": cp_ratio,
        "code_pool_evictions": cp_ev,
        "ttft_max_blindspot_ms": max_diff,
        "roce_window_uncorrectable_delta": roce_window_d,
        "roce_server_uncorrectable_delta": roce_a,
    }
    return exit_code, results, summary


def _make_filler_text(target_tokens: int, seed_tag: str) -> str:
    # Deterministic code-like text (~1.25 words / ~5.2 chars per token on BPE tokenizers)
    chunk_lines = []
    # Empirically ~4.5-5.0 chars/tok for code/prose mix; tune cleanly with 4.2 chars/tok conservative estimate
    target_chars = max(256, int(target_tokens * 4.2))
    idx = 0
    while sum(len(x) for x in chunk_lines) < target_chars:
        chunk_lines.append(
            f"// module {seed_tag} section_{idx:05d}: verify kv_page routing, scheduler admission, "
            f"tensor alignment, and checksum invariant id={idx * 17 + 3}\n"
            f"int handler_{seed_tag}_{idx:05d}(int slot, int pos) {{ return (slot * 31 + pos + {idx}) & 0x3fff; }}\n"
        )
        idx += 1
    return "".join(chunk_lines)


def _http_get_json(base_url: str, path: str, timeout: float = 15.0) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET {path} returned HTTP {resp.status}: {raw[:200]}")
        return json.loads(raw)
    finally:
        conn.close()


def _send_stream_request(
    base_url: str,
    model_name: str,
    req_id: str,
    phase: str,
    is_short: bool,
    messages: list[dict[str, Any]],
    has_tools: bool,
    temperature: float,
    max_tokens: int,
    planned_abort: bool,
    abort_after_ms: float = 150.0,
    timeout_sec: float = 240.0,
) -> RequestRecord:
    rec = RequestRecord(
        req_id=req_id,
        phase=phase,
        is_short=is_short,
        has_tools=has_tools,
        temperature=temperature,
        planned_abort=planned_abort,
    )
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if has_tools:
        payload["tools"] = DEFAULT_TOOLS
        payload["tool_choice"] = "auto"

    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    body = json.dumps(payload).encode("utf-8")

    t0 = time.monotonic()
    conn = conn_cls(host, port, timeout=timeout_sec)
    tool_arg_bufs: dict[int, str] = {}
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        resp = conn.getresponse()
        rec.http_status = resp.status
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            rec.error = f"HTTP {resp.status}: {err_body[:160]}"
            return rec

        first_tok_seen = False
        first_tok_t = 0.0
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                delta = c0.get("delta") or {}
                if not first_tok_seen and (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("tool_calls")
                ):
                    first_tok_seen = True
                    first_tok_t = time.monotonic()
                    rec.client_ttft_ms = (first_tok_t - t0) * 1000.0

                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    fn = tc.get("function") or {}
                    arg_piece = fn.get("arguments")
                    if arg_piece is not None:
                        tool_arg_bufs[idx] = tool_arg_bufs.get(idx, "") + str(arg_piece)

                fr = c0.get("finish_reason")
                if fr:
                    rec.finish_reason = str(fr)

            usage = obj.get("usage")
            if isinstance(usage, dict):
                rec.prompt_tokens = int(usage.get("prompt_tokens", rec.prompt_tokens))
                rec.completion_tokens = int(usage.get("completion_tokens", rec.completion_tokens))
                pdet = usage.get("prompt_tokens_details") or {}
                if isinstance(pdet, dict):
                    rec.cached_tokens = int(pdet.get("cached_tokens", rec.cached_tokens))
                pct = usage.get("prompt_cache_timing")
                if isinstance(pct, dict):
                    req_keys = (
                        "queue_wait_ms",
                        "restore_ms",
                        "stage_upload_ms",
                        "tail_prefill_ms",
                        "post_restore_gap_ms",
                    )
                    if all(k in pct for k in req_keys):
                        rec.timing_present = True
                        rec.ttft_ms = float(pct.get("ttft_ms", 0.0))
                        rec.queue_wait_ms = float(pct["queue_wait_ms"])
                        rec.restore_ms = float(pct["restore_ms"])
                        rec.stage_upload_ms = float(pct["stage_upload_ms"])
                        rec.tail_prefill_ms = float(pct["tail_prefill_ms"])
                        rec.post_restore_gap_ms = float(pct["post_restore_gap_ms"])

            if planned_abort and first_tok_seen and ((time.monotonic() - first_tok_t) * 1000.0 >= abort_after_ms):
                rec.aborted = True
                # Abruptly close socket to emulate mid-flight client disconnect
                if conn.sock is not None:
                    try:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                conn.close()
                rec.client_wall_ms = (time.monotonic() - t0) * 1000.0
                return rec

        rec.client_wall_ms = (time.monotonic() - t0) * 1000.0
        # Validate every emitted tool_call JSON arguments payload when finish_reason == "tool_calls"
        rec.tool_calls_count = len(tool_arg_bufs)
        if tool_arg_bufs and rec.finish_reason == "tool_calls":
            for arg_str in tool_arg_bufs.values():
                try:
                    parsed_args = json.loads(arg_str)
                    if not isinstance(parsed_args, dict):
                        rec.tool_calls_valid = False
                except json.JSONDecodeError:
                    rec.tool_calls_valid = False
        rec.ok = True
        return rec
    except Exception as exc:
        rec.client_wall_ms = (time.monotonic() - t0) * 1000.0
        if planned_abort:
            rec.aborted = True
            return rec
        rec.error = f"{type(exc).__name__}: {exc}"
        return rec
    finally:
        try:
            conn.close()
        except Exception:
            pass


def run_live_gate(args: argparse.Namespace) -> int:
    health_before = _http_get_json(args.url, "/health")
    model_name = args.model or str(health_before.get("model", "DeepSeek-V4.1-Flash"))
    max_seq = int(health_before.get("max_seq_len", 262144))
    shared_tokens = min(args.shared_prefix_tokens, max(16384, max_seq - 8192))
    long_tokens = min(args.long_prompt_tokens, max(24576, max_seq - 8192))

    print(
        f"[eval_prod_agent_gate] target={args.url} model={model_name} max_seq={max_seq} "
        f"shared_prefix~{shared_tokens}tok long~{long_tokens}tok"
    )
    sys.stdout.flush()

    shared_sys = (
        "You are a coding agent. Always inspect repository files with tools when asked, "
        "or answer concisely.\n\n" + _make_filler_text(shared_tokens, "shared_repo_ctx")
    )
    records: list[RequestRecord] = []

    # Phase A: Warm shared prefix + 4-stream concurrent shared-prefix burst (exercises COW + shared_idx + B=4 sparse top-k)
    print("[phase A] Warming shared prefix into Radix cache...")
    sys.stdout.flush()
    warm_rec = _send_stream_request(
        args.url,
        model_name,
        req_id="A0_warm",
        phase="shared_warm",
        is_short=False,
        messages=[
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Call read_file on src/scheduler.cpp lines 1 to 40."},
        ],
        has_tools=True,
        temperature=0.8,
        max_tokens=args.max_tokens,
        planned_abort=False,
    )
    records.append(warm_rec)
    print(
        f"  A0_warm: ok={warm_rec.ok} ptok={warm_rec.prompt_tokens} cached={warm_rec.cached_tokens} "
        f"gen={warm_rec.completion_tokens} fr={warm_rec.finish_reason} ttft={warm_rec.ttft_ms:.1f}ms"
    )

    print("[phase A] Launching 4 concurrent shared-prefix tool-calling streams (T in [0.8, 1.0])...")
    sys.stdout.flush()
    temps_a = [0.8, 0.9, 1.0, 0.85]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = []
        for i in range(4):
            msgs = [
                {"role": "system", "content": shared_sys},
                {
                    "role": "user",
                    "content": (
                        f"Task #{i}: Use read_file to inspect apps/module_{i}.cpp lines {10 * (i + 1)} to {40 + 10 * i} "
                        f"and verify buffer invariants."
                    ),
                },
            ]
            futs.append(
                pool.submit(
                    _send_stream_request,
                    args.url,
                    model_name,
                    f"A{i + 1}_shared",
                    "shared_burst",
                    False,
                    msgs,
                    True,
                    temps_a[i],
                    args.max_tokens,
                    False,
                )
            )
        for fut in futs:
            r = fut.result()
            records.append(r)
            print(
                f"  {r.req_id}: ok={r.ok} ptok={r.prompt_tokens} cached={r.cached_tokens} "
                f"gen={r.completion_tokens} fr={r.finish_reason} tc={r.tool_calls_count} "
                f"qwait={r.queue_wait_ms:.1f}ms ttft={r.ttft_ms:.1f}ms"
            )

    # Phase B: Mixed short (<64K) + long (64K-160K) + ~20% mid-flight aborts across 6 concurrent streams
    # Total planned requests across Phase A + B = 21: 20 with tools (95.2%), 1 unconstrained stop, 4 planned aborts (19.0%)
    print("[phase B] Launching mixed short (<64K) + long + ~20% abort concurrent wave (6 workers)...")
    sys.stdout.flush()
    short_sys = "You are a coding assistant.\n" + _make_filler_text(1024, "short_repo_ctx")
    long_cold_a = "Repository snapshot alpha.\n" + _make_filler_text(long_tokens, "long_cold_alpha")
    long_cold_b = "Repository snapshot beta.\n" + _make_filler_text(int(long_tokens * 0.85), "long_cold_beta")

    # Pre-warm short_sys once so short follow-ups also exercise Radix/Parked bypass deltas
    w_short = _send_stream_request(
        args.url,
        model_name,
        req_id="B0_short_warm",
        phase="mixed_short_long",
        is_short=True,
        messages=[
            {"role": "system", "content": short_sys},
            {"role": "user", "content": "Call read_file on CMakeLists.txt lines 1 to 30."},
        ],
        has_tools=True,
        temperature=0.8,
        max_tokens=args.max_tokens,
        planned_abort=False,
    )
    records.append(w_short)

    wave_specs: list[tuple[str, bool, list[dict[str, Any]], bool, float, bool, float]] = [
        # (req_id, is_short, messages, has_tools, temp, planned_abort, stagger_s)
        (
            "B1_long_cold",
            False,
            [
                {"role": "system", "content": long_cold_a},
                {"role": "user", "content": "Call run_command with 'ctest --output-on-failure'."},
            ],
            True,
            0.9,
            False,
            0.0,
        ),
        (
            "B2_short_hit1",
            True,
            [
                {"role": "system", "content": short_sys},
                {"role": "user", "content": "Call read_file on src/engram.cpp lines 1 to 50."},
            ],
            True,
            0.8,
            False,
            0.15,
        ),
        (
            "B3_short_abort1",
            True,
            [
                {"role": "system", "content": short_sys},
                {"role": "user", "content": "Explain every line of the scheduler in full detail then call read_file."},
            ],
            True,
            1.0,
            True,
            0.25,
        ),
        (
            "B4_short_hit2",
            True,
            [
                {"role": "system", "content": short_sys},
                {"role": "user", "content": "Call edit_file on src/demo.cpp replacing 'a=1' with 'a=2'."},
            ],
            True,
            0.9,
            False,
            0.35,
        ),
        (
            "B5_short_abort2",
            True,
            [
                {"role": "system", "content": short_sys},
                {"role": "user", "content": "List 20 unit test ideas and then call run_command."},
            ],
            True,
            0.85,
            True,
            0.45,
        ),
        (
            "B6_short_fresh1",
            True,
            [
                {"role": "user", "content": "Call read_file on include/g2m/engram.hpp lines 1 to 60."},
            ],
            True,
            1.0,
            False,
            0.55,
        ),
        (
            "B7_long_cold2",
            False,
            [
                {"role": "system", "content": long_cold_b},
                {"role": "user", "content": "Call read_file on docs/architecture.md lines 1 to 40."},
            ],
            True,
            0.8,
            False,
            0.65,
        ),
        (
            "B8_short_hit3",
            True,
            [
                {"role": "system", "content": short_sys},
                {"role": "user", "content": "Call run_command with 'cmake --build build'."},
            ],
            True,
            0.95,
            False,
            0.80,
        ),
        (
            "B9_short_abort3",
            True,
            [
                {"role": "system", "content": short_sys},
                {"role": "user", "content": "Write a detailed architecture review then call read_file on README.md."},
            ],
            True,
            1.0,
            True,
            0.90,
        ),
        (
            "B10_short_fresh2",
            True,
            [
                {"role": "user", "content": "Call read_file on CONTRIBUTING.md lines 1 to 40."},
            ],
            True,
            0.85,
            False,
            1.05,
        ),
        (
            "B11_short_notool",
            True,
            [
                {"role": "system", "content": short_sys},
                {"role": "user", "content": "Reply with exactly one sentence summarizing KV paging."},
            ],
            False,
            0.9,
            False,
            1.20,
        ),
        (
            "B12_short_hit4",
            True,
            [
                {"role": "system", "content": short_sys},
                {"role": "user", "content": "Call edit_file on apps/cli.cpp replacing '15' with '5'."},
            ],
            True,
            0.8,
            False,
            1.35,
        ),
        (
            "B13_long_abort4",
            False,
            [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "Provide a long analysis of every handler function and then call run_command."},
            ],
            True,
            0.95,
            True,
            1.50,
        ),
        (
            "B14_short_hit5",
            True,
            [
                {"role": "system", "content": short_sys},
                {"role": "user", "content": "Call read_file on tools/check_oss_hygiene.py lines 1 to 30."},
            ],
            True,
            1.0,
            False,
            1.65,
        ),
        (
            "B15_short_fresh3",
            True,
            [
                {"role": "user", "content": "Call run_command with 'python3 tools/check_tpc_abi.py'."},
            ],
            True,
            0.8,
            False,
            1.80,
        ),
    ]

    def _run_staggered(spec: tuple[str, bool, list[dict[str, Any]], bool, float, bool, float]) -> RequestRecord:
        rid, is_short, msgs, has_tools, temp, p_abort, stagger_s = spec
        if stagger_s > 0.0:
            time.sleep(stagger_s)
        return _send_stream_request(
            args.url,
            model_name,
            req_id=rid,
            phase="mixed_short_long",
            is_short=is_short,
            messages=msgs,
            has_tools=has_tools,
            temperature=temp,
            max_tokens=args.max_tokens,
            planned_abort=p_abort,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_run_staggered, sp) for sp in wave_specs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            records.append(r)
            print(
                f"  {r.req_id:16s}: ok={r.ok} abort={r.aborted} ptok={r.prompt_tokens} "
                f"cached={r.cached_tokens} gen={r.completion_tokens} fr={r.finish_reason} "
                f"qwait={r.queue_wait_ms:.1f}ms ttft={r.ttft_ms:.1f}ms gap={r.post_restore_gap_ms:.1f}ms"
            )
            sys.stdout.flush()

    # Phase C: Drain active/pending requests and wait for LazyPark idle TTL expiration so zero-leak check is exact
    print(f"[phase C] Draining active requests and waiting up to {args.park_drain_sec}s for parked slots to expire...")
    sys.stdout.flush()
    t_drain = time.monotonic()
    health_after = _http_get_json(args.url, "/health")
    while time.monotonic() - t_drain < args.park_drain_sec:
        act = int(health_after.get("active_requests", 0))
        pend = int(health_after.get("pending_requests", 0))
        parked = int(health_after.get("parked_slots", 0))
        park_pend = int(health_after.get("park_pending_slots", 0))
        leases = int(health_after.get("prefix_active_leases", 0))
        pins = int(health_after.get("prefix_active_pins", 0))
        if act == 0 and pend == 0 and parked == 0 and park_pend == 0 and leases == 0 and pins == 0:
            break
        time.sleep(2.0)
        health_after = _http_get_json(args.url, "/health")

    thr = GateThresholds(
        min_guided_fast_accept_rate=args.min_guided_fast_accept,
        max_short_qwait_p95_ms=args.max_short_qwait_p95_ms,
        max_code_pool_ratio=args.max_code_pool_ratio,
        max_ttft_blindspot_ms=args.max_ttft_blindspot_ms,
        require_shared_idx=not args.skip_shared_idx,
        allow_hw_roce_warn=args.allow_hw_roce_warn,
    )
    exit_code, results, summary = evaluate_gate(health_before, health_after, records, thr)
    _print_report(results, summary)

    if args.out:
        out_obj = {
            "summary": summary,
            "assertions": [asdict(r) for r in results],
            "requests": [asdict(r) for r in records],
            "health_before": health_before,
            "health_after": health_after,
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2)
        print(f"[eval_prod_agent_gate] wrote report to {args.out}")
    return exit_code


def _print_report(results: list[AssertionResult], summary: dict[str, Any]) -> None:
    print("\n=== Production Agent Profile Hard-Gate Assertion Table ===")
    print(f"{'Assertion':38s} | {'Status':7s} | {'Measured':56s} | {'Threshold'}")
    print("-" * 136)
    for r in results:
        print(f"{r.name:38s} | {r.status:7s} | {r.measured:56s} | {r.threshold}")
        if r.detail:
            print(f"  -> {r.detail}")
    print("-" * 136)
    print(f"VERDICT: {summary['verdict']} (exit_code={summary['exit_code']})")


def _make_synthetic_good() -> tuple[dict[str, Any], dict[str, Any], list[RequestRecord]]:
    before = {
        "guided_steps_total": 100,
        "guided_fast_accepts_total": 98,
        "engram": {
            "residency_mode": "mlock",
            "residency_ready": True,
            "keeper_detected": True,
            "resident_ratio": 1.0,
            "io_engine": "mmap",
            "shard_resident_l1": True,
            "shard_resident_l14": True,
            "io_reads": 0,
        },
        "kv_pool_cow_shares": 10,
        "shared_idx_batched_pages": 50,
        "shared_idx_single_pages": 20,
        "roce_uncorrectable_delta": 0,
        "roce_degraded": False,
    }
    after = {
        "active_requests": 0,
        "pending_requests": 0,
        "parked_slots": 0,
        "prefix_active_leases": 0,
        "prefix_leased_blocks": 0,
        "prefix_active_pins": 0,
        "guided_steps_total": 1100,
        "guided_fast_accepts_total": 1078,
        "engram": {
            "residency_mode": "mlock",
            "residency_ready": True,
            "keeper_detected": True,
            "resident_ratio": 1.0,
            "io_engine": "mmap",
            "shard_resident_l1": True,
            "shard_resident_l14": True,
            "io_reads": 0,
        },
        "kv_pool_cow_shares": 154,
        "shared_idx_batched_pages": 2462,
        "shared_idx_single_pages": 964,
        "hbm_breakdown": {
            "code_pool_used_bytes": 65 * (1 << 20),
            "code_pool_cap_bytes": 85 * (1 << 20),
            "code_pool_evictions": 0,
        },
        "code_pool_fb128_degraded_f2": False,
        "slowpath_degraded": False,
        "slowpath_alerts": [],
        "roce_uncorrectable_delta": 0,
        "roce_degraded": False,
    }
    recs: list[RequestRecord] = []
    for i in range(20):
        is_abort = i >= 16
        recs.append(
            RequestRecord(
                req_id=f"r{i}",
                phase="mixed_short_long" if i < 12 else "shared_burst",
                is_short=(i < 12),
                has_tools=(i != 19),  # 19/20 = 95%
                temperature=0.9,
                planned_abort=is_abort,
                aborted=is_abort,
                ok=not is_abort,
                prompt_tokens=2048 if i < 12 else 72000,
                completion_tokens=64,
                finish_reason="tool_calls" if (i != 19 and not is_abort) else "stop",
                tool_calls_count=1 if (i != 19 and not is_abort) else 0,
                tool_calls_valid=True,
                timing_present=True,
                ttft_ms=520.0,
                queue_wait_ms=120.0,
                restore_ms=40.0,
                stage_upload_ms=10.0,
                tail_prefill_ms=345.0,
                post_restore_gap_ms=5.0,
            )
        )
    return before, after, recs


def run_self_test() -> int:
    thr = GateThresholds()

    def expect(label: str, before: dict[str, Any], after: dict[str, Any], recs: list[RequestRecord], want_rc: int, want_failed_name: str = "") -> None:
        rc, res, _ = evaluate_gate(before, after, recs, thr)
        if rc != want_rc:
            raise AssertionError(f"[SELF-TEST FAIL] {label}: got rc={rc}, want={want_rc}, res={res}")
        if want_failed_name:
            hit = [r for r in res if r.name == want_failed_name and r.status in ("SW-FAIL", "HW-WARN")]
            if not hit:
                raise AssertionError(f"[SELF-TEST FAIL] {label}: expected {want_failed_name} to fail/warn, got {res}")
        print(f"  [PASS] self-test: {label} (rc={rc})")

    # 1. Good baseline passes
    b, a, r = _make_synthetic_good()
    expect("healthy_baseline", b, a, r, EXIT_PASS)

    # 2. Guided fast-accept regression -> SW-FAIL
    b, a, r = _make_synthetic_good()
    a["guided_fast_accepts_total"] = b["guided_fast_accepts_total"]  # 0%
    expect("guided_zero_fast_accept", b, a, r, EXIT_SW_FAIL, "guided_fast_accept_and_json")

    # 3. Malformed tool_calls JSON -> SW-FAIL
    b, a, r = _make_synthetic_good()
    r[0].tool_calls_valid = False
    expect("invalid_tool_json", b, a, r, EXIT_SW_FAIL, "guided_fast_accept_and_json")

    # 4. Engram mlock pread fallback -> SW-FAIL
    b, a, r = _make_synthetic_good()
    a["engram"]["io_engine"] = "pread"
    a["engram"]["io_reads"] = 1000
    expect("engram_pread_fallback", b, a, r, EXIT_SW_FAIL, "engram_zero_syscall_residency")

    # 5. Short-request starvation (>5000ms p95) -> SW-FAIL
    b, a, r = _make_synthetic_good()
    for rec in r[:12]:
        rec.queue_wait_ms = 6500.0
        rec.ttft_ms = 6900.0
    expect("short_request_starvation", b, a, r, EXIT_SW_FAIL, "short_request_anti_starvation")

    # 6. Shared-page Indexer inactive -> SW-FAIL
    b, a, r = _make_synthetic_good()
    a["shared_idx_batched_pages"] = b["shared_idx_batched_pages"]
    expect("shared_idx_inactive", b, a, r, EXIT_SW_FAIL, "shared_idx_batching")

    # 7. code_pool pressure / eviction / fb128 degradation -> SW-FAIL
    b, a, r = _make_synthetic_good()
    a["hbm_breakdown"]["code_pool_used_bytes"] = 80 * (1 << 20)  # 94.1% >= 92%
    expect("code_pool_ratio_breach", b, a, r, EXIT_SW_FAIL, "code_pool_safety")
    b, a, r = _make_synthetic_good()
    a["hbm_breakdown"]["code_pool_evictions"] = 1
    expect("code_pool_eviction", b, a, r, EXIT_SW_FAIL, "code_pool_safety")
    b, a, r = _make_synthetic_good()
    a["code_pool_fb128_degraded_f2"] = True
    expect("code_pool_fb128_f2", b, a, r, EXIT_SW_FAIL, "code_pool_safety")

    # 8. TTFT blind spot -> SW-FAIL
    b, a, r = _make_synthetic_good()
    r[1].ttft_ms = 900.0  # sum of parts is 520.0 -> 380ms blind spot!
    expect("ttft_blindspot", b, a, r, EXIT_SW_FAIL, "ttft_zero_blindspot")

    # 9. Post-drain leaked lease / pin / SW alert -> SW-FAIL
    b, a, r = _make_synthetic_good()
    a["prefix_active_leases"] = 1
    expect("leaked_prefix_lease", b, a, r, EXIT_SW_FAIL, "post_drain_zero_leaks_and_sw_alerts")
    b, a, r = _make_synthetic_good()
    a["slowpath_degraded"] = True
    a["slowpath_alerts"] = ["code_pool_pressure"]
    expect("active_sw_slowpath_alert", b, a, r, EXIT_SW_FAIL, "post_drain_zero_leaks_and_sw_alerts")

    # 10. RoCE physical NIC error (all SW checks pass) -> distinct HW-WARN exit code 2!
    b, a, r = _make_synthetic_good()
    a["roce_uncorrectable_delta"] = 14
    a["roce_degraded"] = True
    a["slowpath_degraded"] = True
    a["slowpath_alerts"] = ["roce_degraded"]
    expect("roce_hw_warn_distinct", b, a, r, EXIT_HW_WARN, "roce_hardware_integrity")

    print("[ALL PASS] eval_prod_agent_gate.py --self-test (13/13 redline cases verified!)")
    return EXIT_PASS


def main() -> int:
    ap = argparse.ArgumentParser(description="Production coding-agent profile replay & fast-path hard gate")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU assertion self-tests (no server required)")
    ap.add_argument("--url", default="http://127.0.0.1:8081", help="Target g2m_server base URL")
    ap.add_argument("--model", default="", help="Override served model name (defaults to /health model)")
    ap.add_argument("--shared-prefix-tokens", type=int, default=72000, help="Approx shared prefix length for COW/shared_idx burst")
    ap.add_argument("--long-prompt-tokens", type=int, default=80000, help="Approx cold long prompt length for mixed short+long wave")
    ap.add_argument("--max-tokens", type=int, default=256, help="Per-request max_tokens")
    ap.add_argument("--park-drain-sec", type=int, default=135, help="Max seconds to wait for LazyPark TTL expiration post-drain")
    ap.add_argument("--min-guided-fast-accept", type=float, default=0.90)
    ap.add_argument("--max-short-qwait-p95-ms", type=float, default=5000.0)
    ap.add_argument("--max-code-pool-ratio", type=float, default=0.92)
    ap.add_argument("--max-ttft-blindspot-ms", type=float, default=5.0)
    ap.add_argument("--skip-shared-idx", action="store_true", help="Explicitly exempt shared_idx assertion for non-paged topologies")
    ap.add_argument("--allow-hw-roce-warn", action="store_true", help="Exit 0 on [HW-WARN]-only RoCE NIC errors (still printed loudly)")
    ap.add_argument("--out", default="", help="Optional JSON report output path")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    return run_live_gate(args)


if __name__ == "__main__":
    raise SystemExit(main())
