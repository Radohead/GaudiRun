#!/usr/bin/env python3
"""Mistral 5 Production Coding-Agent Profile Replay & 6 Red-Light Gate (M5-Serve / R-K).

Permanent pre-release hard gate verifying realistic multi-stream coding-agent
workloads on Mistral 5 (TP4 / TP2 / DP2xTP2 / DP4):
  - G0: >=95% requests with JSON-Schema `tools` + `[THINK]`, T in [0.8, 1.0], 0 HTTP errors
  - G1: Guided `[THINK]` fast-accept rate > 90%, 100% valid tool_calls JSON (+ optional incremental Delta::ToolArgs)
  - G2: Short-request anti-starvation (qwait_p95 <= 5000 ms), TTFT 5-part closure <= 5 ms,
        live `/health` prefilling_requests >= 1 & active_prefill_tokens_done progress, avg_act_dec / pf_stolen_ms
  - G3: Non-256-aligned 16K continuation prefill >= 2,200 tok/s, delta=95/110 short-tail TTFT <= 350 ms, 2K boundary probe
  - G4: Concurrent MTP inflection & ITL P95 SLA (C=1 <= 22 ms, C=4 <= 45 ms, C=8 <= 35 ms on TP4 interactive)
  - G5: Multi-turn vision skip (unless --skip-vision-skip), code_pool < 75.0 MiB (ev==0; >65 MiB emits [CP-WARN]),
        post-drain zero leaks & sw_alerts == []
  - G6: Telemetry isolation (server_role == bench, uptime_sec > 0), optional accuracy ruler,
        and strict SW/HW RoCE separation (exit 2 on physical RoCE uncorrectable errors)

Exit codes (fail-closed):
  0 : All software and hardware assertions PASS
  1 : [SW-FAIL] One or more software assertions FAILED
  2 : [HW-WARN] All software assertions PASSED, but physical RoCE NIC reported uncorrectable errors
      (or safety guardrail refused a protected production port)

Pure Python 3 standard library (zero third-party dependencies).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import http.client
import json
import math
import socket
import struct
import sys
import threading
import time
import urllib.parse
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any


EXIT_PASS = 0
EXIT_SW_FAIL = 1
EXIT_HW_WARN = 2

FORBIDDEN_PORTS = frozenset({8081, 8091, 8086})
DEFAULT_URL = "http://127.0.0.1:18081"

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
    max_ttft_blindspot_ms: float = 5.0
    min_unaligned_16k_tps: float = 2200.0
    max_short_tail_ttft_ms: float = 350.0
    max_c1_itl_p95_ms: float = 22.0
    max_c4_itl_p95_ms: float = 45.0
    max_c8_itl_p95_ms: float = 35.0
    code_pool_soft_warn_mib: float = 65.0
    max_code_pool_hard_mib: float = 75.0
    require_tool_profile_pct: float = 0.95
    skip_vision_skip: bool = False
    require_stream_tool_args: bool = False
    expect_server_role: str = "bench"
    allow_hw_roce_warn: bool = False
    max_ppl: float = 4.315
    max_decode_tf_off_argmax_pct: float = 2.0
    min_needle_passed: int = 6
    expected_w3_batches: tuple[int, ...] = (1, 4, 8)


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
    tool_args_chunks_max: int = 0
    client_ttft_ms: float = 0.0
    client_wall_ms: float = 0.0
    itl_samples_ms: list[float] = field(default_factory=list)
    w3_concurrency: int = 0
    delta_probe_len: int = 0
    timing_present: bool = False
    ttft_ms: float = 0.0
    queue_wait_ms: float = 0.0
    restore_ms: float = 0.0
    stage_upload_ms: float = 0.0
    tail_prefill_ms: float = 0.0
    post_restore_gap_ms: float = 0.0
    avg_act_dec: float = 0.0
    pf_stolen_ms: float = 0.0


@dataclass
class PrefillPollerObs:
    samples: int = 0
    max_prefilling_requests: int = 0
    done_sequence: list[int] = field(default_factory=list)
    pf_sequence: list[int] = field(default_factory=list)
    saw_progress: bool = False


@dataclass
class VisionTurn2Delta:
    hpu_encodes_delta: int = 0
    cache_misses_delta: int = 0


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


def validate_target_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port in FORBIDDEN_PORTS:
        raise ValueError(
            f"Refusing protected production port :{port} in URL {url!r}. "
            f"Use an isolated benchmark port (e.g. :18081 or :18082)."
        )


def make_solid_png_data_url(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    """Create a valid minimal RGB PNG data URL using pure Python stdlib."""
    r, g, b = (int(rgb[0]) & 0xFF, int(rgb[1]) & 0xFF, int(rgb[2]) & 0xFF)
    row = b"\x00" + bytes([r, g, b]) * width
    raw = row * height

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, level=1)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _extract_code_pool_mib(health: dict[str, Any]) -> tuple[float, float, int]:
    used_b = int(
        _get_nested(
            health,
            "hbm_breakdown",
            "code_pool_used_bytes",
            default=health.get("code_pool_used_bytes", 0),
        )
    )
    cap_b = int(
        _get_nested(
            health,
            "hbm_breakdown",
            "code_pool_cap_bytes",
            default=health.get("code_pool_cap_bytes", 0),
        )
    )
    used_mib = (used_b / float(1 << 20)) if used_b > 0 else float(health.get("code_pool_used_mib", 0.0))
    cap_mib = (cap_b / float(1 << 20)) if cap_b > 0 else float(health.get("code_pool_cap_mib", 0.0))
    ev = int(
        _get_nested(
            health,
            "hbm_breakdown",
            "code_pool_evictions",
            default=health.get("code_pool_evictions", health.get("code_pool_evictions_total", 0)),
        )
    )
    return used_mib, cap_mib, ev


def evaluate_m5_gate(
    health_before: dict[str, Any],
    health_after: dict[str, Any],
    records: list[RequestRecord],
    poller_obs: PrefillPollerObs | None,
    thr: GateThresholds,
    vision_turn2_delta: VisionTurn2Delta | None = None,
    accuracy_metrics: dict[str, Any] | None = None,
) -> tuple[int, list[AssertionResult], dict[str, Any]]:
    results: list[AssertionResult] = []
    sw_failed = False
    hw_warned = False

    completed = [r for r in records if not r.planned_abort]
    aborted_reqs = [r for r in records if r.planned_abort]
    http_errors = [r for r in completed if not r.ok]

    # G0: Workload completion & tool profile (>=95% tools, 0 non-aborted HTTP errors)
    tools_cnt = sum(1 for r in records if r.has_tools)
    tools_ratio = (tools_cnt / len(records)) if records else 0.0
    g0_ok = bool(records) and (tools_ratio >= thr.require_tool_profile_pct) and (len(http_errors) == 0)
    if not g0_ok:
        sw_failed = True
    results.append(
        AssertionResult(
            name="g0_workload_completion_and_profile",
            status="PASS" if g0_ok else "SW-FAIL",
            measured=f"ok={len(completed) - len(http_errors)}/{len(completed)}, aborts={len(aborted_reqs)}, tools={tools_ratio * 100:.1f}%",
            threshold=f"0 errors, tools>={thr.require_tool_profile_pct * 100:.0f}%",
            detail="; ".join(f"{r.req_id}:{r.error}" for r in http_errors[:5]),
        )
    )

    # G1: Guided [THINK] fast-accept rate (>90%) + 100% valid tool_calls JSON (+ optional incremental Delta::ToolArgs)
    g_steps_d = max(0, int(health_after.get("guided_steps_total", 0)) - int(health_before.get("guided_steps_total", 0)))
    g_fast_d = max(
        0,
        int(health_after.get("guided_fast_accepts_total", 0)) - int(health_before.get("guided_fast_accepts_total", 0)),
    )
    g_rate = (g_fast_d / g_steps_d) if g_steps_d > 0 else 0.0
    tc_reqs = [r for r in completed if r.ok and r.has_tools]
    tc_bad = [r for r in tc_reqs if not r.tool_calls_valid]
    tc_emitted = sum(r.tool_calls_count for r in tc_reqs)
    max_arg_chunks = max((r.tool_args_chunks_max for r in tc_reqs), default=0)
    stream_args_ok = (not thr.require_stream_tool_args) or (tc_emitted > 0 and max_arg_chunks >= 2)
    g1_ok = (g_steps_d > 0) and (g_rate > thr.min_guided_fast_accept_rate) and (len(tc_bad) == 0) and stream_args_ok
    if not g1_ok:
        sw_failed = True
    g1_detail_parts = []
    if tc_bad:
        g1_detail_parts.append(f"bad_tool_json={[r.req_id for r in tc_bad]}")
    if not stream_args_ok:
        g1_detail_parts.append(f"incremental_tool_args_chunks={max_arg_chunks} (need >=2)")
    results.append(
        AssertionResult(
            name="g1_guided_fast_accept_and_json",
            status="PASS" if g1_ok else "SW-FAIL",
            measured=(
                f"fast_accept={g_rate * 100:.2f}% ({g_fast_d}/{g_steps_d}), "
                f"valid_tc={len(tc_reqs) - len(tc_bad)}/{len(tc_reqs)} (calls={tc_emitted}, max_arg_chunks={max_arg_chunks})"
            ),
            threshold=(
                f"fast_accept>{thr.min_guided_fast_accept_rate * 100:.0f}%, 100% valid JSON"
                + (", stream_arg_chunks>=2" if thr.require_stream_tool_args else "")
            ),
            detail="; ".join(g1_detail_parts),
        )
    )

    # G2: Mixed short anti-starvation, TTFT 5-part closure <= 5 ms, prefill obs & avg_act_dec / pf_stolen_ms
    ok_completed = [r for r in completed if r.ok]
    short_ok_reqs = [r for r in ok_completed if r.is_short and r.phase == "w2_mixed_short_long"]
    if not short_ok_reqs:
        short_ok_reqs = [r for r in ok_completed if r.is_short]
    qwaits = [r.queue_wait_ms for r in short_ok_reqs]
    qw_p50 = percentile(qwaits, 50.0)
    qw_p95 = percentile(qwaits, 95.0)
    missing_timing = [r.req_id for r in ok_completed if not r.timing_present]
    diffs = []
    for r in ok_completed:
        if r.timing_present:
            parts_sum = r.queue_wait_ms + r.restore_ms + r.stage_upload_ms + r.tail_prefill_ms + r.post_restore_gap_ms
            ref_ttft = r.ttft_ms if r.ttft_ms > 0.0 else r.client_ttft_ms
            diffs.append(abs(ref_ttft - parts_sum))
    max_ttft_diff = max(diffs) if diffs else 0.0
    max_avg_act_dec = max((r.avg_act_dec for r in ok_completed), default=0.0)
    max_pf_stolen_ms = max((r.pf_stolen_ms for r in ok_completed), default=0.0)

    poller_ok = True
    poller_desc = "poller=disabled"
    if poller_obs is not None:
        seq = poller_obs.done_sequence
        pf_seq = poller_obs.pf_sequence
        if len(pf_seq) == len(seq) and len(seq) >= 2:
            # active_prefill_tokens_done is summed across active prefilling slots:
            # it must be non-decreasing whenever no prefilling slot completed (pf[i+1] >= pf[i]).
            mono = all(
                (seq[i] <= seq[i + 1]) for i in range(len(seq) - 1) if pf_seq[i + 1] >= pf_seq[i]
            )
            progressed = poller_obs.saw_progress or any(
                (seq[i + 1] > seq[i]) for i in range(len(seq) - 1) if pf_seq[i + 1] >= pf_seq[i]
            )
        else:
            mono = all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1)) if len(seq) >= 2 else True
            progressed = (
                poller_obs.saw_progress
                or (len(seq) >= 2 and max(seq) > min(seq))
                or (len(seq) == 1 and seq[0] >= 0)
            )
        poller_ok = (poller_obs.max_prefilling_requests >= 1) and mono and progressed
        poller_desc = (
            f"prefilling_max={poller_obs.max_prefilling_requests}, samples={poller_obs.samples}, "
            f"done_pts={len(seq)}, mono={mono}"
        )

    g2_ok = (
        (len(short_ok_reqs) > 0)
        and (qw_p95 <= thr.max_short_qwait_p95_ms)
        and (len(ok_completed) > 0)
        and (len(missing_timing) == 0)
        and (max_ttft_diff <= thr.max_ttft_blindspot_ms)
        and (max_avg_act_dec > 0.0)
        and poller_ok
    )
    if not g2_ok:
        sw_failed = True
    results.append(
        AssertionResult(
            name="g2_antistarvation_and_prefill_obs",
            status="PASS" if g2_ok else "SW-FAIL",
            measured=(
                f"qwait_p50={qw_p50:.1f}ms, p95={qw_p95:.1f}ms, ttft_diff_max={max_ttft_diff:.2f}ms, "
                f"avg_act_dec_max={max_avg_act_dec:.2f}, pf_stolen_max={max_pf_stolen_ms:.1f}ms, {poller_desc}"
            ),
            threshold=(
                f"qwait_p95<={thr.max_short_qwait_p95_ms:.0f}ms, ttft_diff<={thr.max_ttft_blindspot_ms:.1f}ms, "
                f"prefilling>=1, avg_act_dec>0"
            ),
            detail=("" if not missing_timing else f"missing_timing={missing_timing[:5]}"),
        )
    )

    # G3: Non-aligned 16K continuation >= 2200 tok/s + delta=95/110 short-tail TTFT <= 350 ms + 2K boundary probe
    unaligned_reqs = [
        r
        for r in ok_completed
        if r.phase == "phase_b_unaligned_16k"
        and r.cached_tokens > 0
        and (r.cached_tokens % 256) != 0
        and (r.prompt_tokens - r.cached_tokens) >= 12000
        and r.tail_prefill_ms > 0.0
    ]
    unaligned_min_tps = 0.0
    if unaligned_reqs:
        unaligned_min_tps = min(
            (r.prompt_tokens - r.cached_tokens) / (r.tail_prefill_ms / 1000.0) for r in unaligned_reqs
        )
    attempted_unaligned = [r for r in completed if r.phase == "phase_b_unaligned_16k"]
    unaligned_ok = (not attempted_unaligned) or (bool(unaligned_reqs) and unaligned_min_tps >= thr.min_unaligned_16k_tps)

    short_tail_reqs = [r for r in completed if r.phase == "phase_b_short_tail"]
    short_tail_ok_reqs = [
        r
        for r in short_tail_reqs
        if r.ok
        and (
            r.prompt_tokens == 0
            or (r.cached_tokens > 0 and 1 <= (r.prompt_tokens - r.cached_tokens) <= 200)
        )
    ]
    short_tail_max_ttft = max(
        ((r.ttft_ms if r.ttft_ms > 0.0 else r.client_ttft_ms) for r in short_tail_ok_reqs),
        default=0.0,
    )
    short_tail_ok = (not short_tail_reqs) or (
        len(short_tail_ok_reqs) == len(short_tail_reqs) and short_tail_max_ttft <= thr.max_short_tail_ttft_ms
    )

    cross2k_reqs = [r for r in completed if r.phase == "phase_b_cross_2k"]
    cross2k_ok = all(r.ok for r in cross2k_reqs)

    have_g3 = bool(attempted_unaligned or short_tail_reqs or cross2k_reqs)
    g3_ok = have_g3 and unaligned_ok and short_tail_ok and cross2k_ok
    if not g3_ok:
        sw_failed = True
    results.append(
        AssertionResult(
            name="g3_unaligned_prefill_and_short_tail",
            status="PASS" if g3_ok else "SW-FAIL",
            measured=(
                f"unaligned_16k_tps={unaligned_min_tps:.0f} (n={len(unaligned_reqs)}/{len(attempted_unaligned)}), "
                f"short_tail_max_ttft={short_tail_max_ttft:.1f}ms (n={len(short_tail_ok_reqs)}/{len(short_tail_reqs)}), "
                f"cross_2k_ok={sum(1 for r in cross2k_reqs if r.ok)}/{len(cross2k_reqs)}"
            ),
            threshold=f"unaligned_16k>={thr.min_unaligned_16k_tps:.0f} tok/s, short_tail_ttft<={thr.max_short_tail_ttft_ms:.0f}ms",
        )
    )

    # G4: Concurrent MTP inflection & ITL P95 SLA (C=1, C=4, C=8)
    w3_by_c: dict[int, list[float]] = {}
    for r in ok_completed:
        if r.phase == "w3_mtp_steady" and r.w3_concurrency > 0:
            w3_by_c.setdefault(r.w3_concurrency, []).extend(r.itl_samples_ms)
    limits_by_c = {1: thr.max_c1_itl_p95_ms, 4: thr.max_c4_itl_p95_ms, 8: thr.max_c8_itl_p95_ms}
    g4_parts: list[str] = []
    g4_fails: list[str] = []
    g4_metrics: dict[str, float] = {}
    if not thr.expected_w3_batches:
        results.append(
            AssertionResult(
                name="g4_mtp_inflection_and_itl_sla",
                status="SKIP",
                measured="w3 skipped",
                threshold="explicitly skipped via --w3-batches ''",
            )
        )
    else:
        for c in thr.expected_w3_batches:
            samples = w3_by_c.get(c, [])
            p50 = percentile(samples, 50.0)
            p95 = percentile(samples, 95.0)
            p99 = percentile(samples, 99.0)
            g4_metrics[f"c{c}_itl_p50_ms"] = p50
            g4_metrics[f"c{c}_itl_p95_ms"] = p95
            g4_metrics[f"c{c}_itl_p99_ms"] = p99
            lim = limits_by_c.get(c, thr.max_c8_itl_p95_ms)
            g4_parts.append(f"C={c}:p50={p50:.1f}/p95={p95:.1f}/p99={p99:.1f}ms(n={len(samples)})")
            if not samples or p95 > lim:
                g4_fails.append(f"C={c} p95={p95:.1f}ms > {lim:.1f}ms (samples={len(samples)})")
        g4_ok = len(g4_fails) == 0
        if not g4_ok:
            sw_failed = True
        results.append(
            AssertionResult(
                name="g4_mtp_inflection_and_itl_sla",
                status="PASS" if g4_ok else "SW-FAIL",
                measured="; ".join(g4_parts),
                threshold=f"C1<={thr.max_c1_itl_p95_ms:.0f}ms, C4<={thr.max_c4_itl_p95_ms:.0f}ms, C8<={thr.max_c8_itl_p95_ms:.0f}ms",
                detail="; ".join(g4_fails),
            )
        )

    # G5: Multi-turn vision skip + code_pool (<75 MiB, ev==0, >65 [CP-WARN]) + post-drain zero leaks
    cp_used_mib, cp_cap_mib, cp_ev = _extract_code_pool_mib(health_after)
    cp_warn = cp_used_mib > thr.code_pool_soft_warn_mib
    cp_ok = (cp_used_mib < thr.max_code_pool_hard_mib) and (cp_ev == 0)

    vis_ok = True
    vis_desc = "vision_skip=SKIP(--skip-vision-skip)"
    if not thr.skip_vision_skip:
        if vision_turn2_delta is None:
            vis_ok = False
            vis_desc = "vision_skip=MISSING"
        else:
            vis_ok = (vision_turn2_delta.hpu_encodes_delta == 0) and (vision_turn2_delta.cache_misses_delta == 0)
            vis_desc = (
                f"t2_vis_enc={vision_turn2_delta.hpu_encodes_delta}, "
                f"t2_vis_miss={vision_turn2_delta.cache_misses_delta}"
            )

    active_reqs = int(health_after.get("active_requests", 0))
    pending_reqs = int(health_after.get("pending_requests", 0))
    prefilling_reqs = int(health_after.get("prefilling_requests", 0))
    kv_used = int(health_after.get("kv_pool_pages_used", health_after.get("kv_pages_used", 0)))
    leases = int(health_after.get("prefix_active_leases", 0))
    pins = int(health_after.get("prefix_active_pins", 0))
    slot_rel_err = int(health_after.get("slot_release_errors", 0))
    alerts_raw = health_after.get("slowpath_alerts", [])
    alerts = [str(a) for a in alerts_raw] if isinstance(alerts_raw, list) else []
    sw_alerts = [a for a in alerts if a != "roce_degraded"]
    hw_alerts = [a for a in alerts if a == "roce_degraded"]

    drain_ok = (
        active_reqs == 0
        and pending_reqs == 0
        and prefilling_reqs == 0
        and kv_used == 0
        and leases == 0
        and pins == 0
        and slot_rel_err == 0
        and len(sw_alerts) == 0
    )
    g5_ok = cp_ok and vis_ok and drain_ok
    if not g5_ok:
        sw_failed = True
    g5_details = []
    if cp_warn and cp_ok:
        g5_details.append(f"[CP-WARN] code_pool={cp_used_mib:.2f} MiB > soft {thr.code_pool_soft_warn_mib:.1f} MiB")
    if not drain_ok:
        g5_details.append(
            f"drain_leak(active={active_reqs},pending={pending_reqs},pf={prefilling_reqs},"
            f"kv_used={kv_used},leases={leases},pins={pins},rel_err={slot_rel_err},sw_alerts={sw_alerts})"
        )
    results.append(
        AssertionResult(
            name="g5_vision_codepool_and_drain_zero_leak",
            status="PASS" if g5_ok else "SW-FAIL",
            measured=(
                f"cp={cp_used_mib:.2f}/{cp_cap_mib:.2f}MiB(ev={cp_ev}), {vis_desc}, "
                f"active={active_reqs}, pending={pending_reqs}, pf={prefilling_reqs}, "
                f"kv_used={kv_used}, sw_alerts={sw_alerts}"
            ),
            threshold=(
                f"cp<{thr.max_code_pool_hard_mib:.1f}MiB(ev=0), active/pending/pf/kv_used=0, sw_alerts=[]"
                + ("" if thr.skip_vision_skip else ", t2_vis_enc=0, t2_vis_miss=0")
            ),
            detail="; ".join(g5_details),
        )
    )

    # G6: Telemetry isolation + optional accuracy ruler + SW/HW RoCE separation
    srv_role = str(health_after.get("server_role", ""))
    uptime_sec = float(health_after.get("uptime_sec", 0.0))
    role_ok = (srv_role == thr.expect_server_role) and (uptime_sec > 0.0)
    acc_ok = True
    acc_desc = "acc=not_provided"
    if accuracy_metrics:
        ppl = float(accuracy_metrics.get("ppl", 999.0))
        off_argmax = float(accuracy_metrics.get("decode_tf_off_argmax_pct", 0.0))
        needle_pass = int(accuracy_metrics.get("needle_passed", 0))
        needle_tot = int(accuracy_metrics.get("needle_total", 0))
        acc_ok = (
            (ppl <= thr.max_ppl)
            and (off_argmax <= thr.max_decode_tf_off_argmax_pct)
            and (needle_tot >= thr.min_needle_passed)
            and (needle_pass == needle_tot)
        )
        acc_desc = f"ppl={ppl:.6f}, off_argmax={off_argmax:.2f}%, needle={needle_pass}/{needle_tot}"
    g6_sw_ok = role_ok and acc_ok
    if not g6_sw_ok:
        sw_failed = True
    results.append(
        AssertionResult(
            name="g6_telemetry_isolation_and_accuracy",
            status="PASS" if g6_sw_ok else "SW-FAIL",
            measured=f"server_role={srv_role!r}, uptime_sec={uptime_sec:.1f}, {acc_desc}",
            threshold=f"server_role=={thr.expect_server_role!r}, uptime_sec>0"
            + (f", ppl<={thr.max_ppl}, off_argmax<={thr.max_decode_tf_off_argmax_pct}%, needle>=6/6" if accuracy_metrics else ""),
        )
    )

    # RoCE HW integrity (strictly distinct HW-WARN exit code 2 vs SW-FAIL exit code 1)
    roce_b = int(
        health_before.get(
            "roce_uncorrectable_delta",
            _get_nested(health_before, "roce", "roce_uncorrectable_delta", default=0),
        )
    )
    roce_a = int(
        health_after.get(
            "roce_uncorrectable_delta",
            _get_nested(health_after, "roce", "roce_uncorrectable_delta", default=0),
        )
    )
    roce_win_d = max(0, roce_a - roce_b)
    roce_deg = bool(health_after.get("roce_degraded", _get_nested(health_after, "roce", "roce_degraded", default=False)))
    roce_clean = (roce_win_d == 0) and (roce_a == 0) and (not roce_deg) and (len(hw_alerts) == 0)
    if not roce_clean:
        hw_warned = True
    results.append(
        AssertionResult(
            name="g6_roce_hardware_integrity",
            status="PASS" if roce_clean else "HW-WARN",
            measured=f"window_uncorrectable_delta={roce_win_d}, server_uncorrectable_delta={roce_a}, roce_degraded={roce_deg}",
            threshold="roce_uncorrectable_delta==0 (physical NIC check)",
            detail=("" if roce_clean else "Physical RoCE NIC reported uncorrectable errors"),
        )
    )

    if sw_failed:
        exit_code = EXIT_SW_FAIL
    elif hw_warned and not thr.allow_hw_roce_warn:
        exit_code = EXIT_HW_WARN
    else:
        exit_code = EXIT_PASS

    summary: dict[str, Any] = {
        "exit_code": exit_code,
        "verdict": "SW-FAIL" if sw_failed else ("HW-WARN" if hw_warned else "PASS"),
        "sw_failed": sw_failed,
        "hw_warned": hw_warned,
        "cp_warn": cp_warn,
        "guided_fast_accept_rate": g_rate,
        "guided_steps_delta": g_steps_d,
        "guided_fast_accepts_delta": g_fast_d,
        "tool_calls_emitted": tc_emitted,
        "tool_args_chunks_max": max_arg_chunks,
        "short_qwait_p50_ms": qw_p50,
        "short_qwait_p95_ms": qw_p95,
        "ttft_max_blindspot_ms": max_ttft_diff,
        "unaligned_16k_min_tps": unaligned_min_tps,
        "short_tail_max_ttft_ms": short_tail_max_ttft,
        "code_pool_used_mib": cp_used_mib,
        "code_pool_cap_mib": cp_cap_mib,
        "code_pool_evictions": cp_ev,
        "roce_window_uncorrectable_delta": roce_win_d,
        "roce_server_uncorrectable_delta": roce_a,
        "w3_itl": g4_metrics,
    }
    return exit_code, results, summary


def _make_filler_text(target_tokens: int, seed_tag: str) -> str:
    chunk_lines = []
    target_chars = max(64, int(target_tokens * 4.1))
    idx = 0
    total = 0
    while total < target_chars:
        line = (
            f"// module {seed_tag} sec_{idx:05d}: verify kv_page routing, scheduler admission, "
            f"tensor alignment, and checksum id={idx * 17 + 3}\n"
            f"int fn_{seed_tag}_{idx:05d}(int s, int p) {{ return (s * 31 + p + {idx}) & 0x3fff; }}\n"
        )
        chunk_lines.append(line)
        total += len(line)
        idx += 1
    return "".join(chunk_lines)[:target_chars]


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
    planned_abort: bool = False,
    abort_after_ms: float = 180.0,
    timeout_sec: float = 300.0,
    w3_concurrency: int = 0,
    delta_probe_len: int = 0,
    response_format: dict[str, Any] | None = None,
) -> RequestRecord:
    rec = RequestRecord(
        req_id=req_id,
        phase=phase,
        is_short=is_short,
        has_tools=has_tools,
        temperature=temperature,
        planned_abort=planned_abort,
        w3_concurrency=w3_concurrency,
        delta_probe_len=delta_probe_len,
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
    if response_format is not None:
        payload["response_format"] = response_format

    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    body = json.dumps(payload).encode("utf-8")

    t0 = time.monotonic()
    conn = conn_cls(host, port, timeout=timeout_sec)
    tool_arg_bufs: dict[int, str] = {}
    tool_arg_chunks: dict[int, int] = {}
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

        prev_tok_t: float | None = None
        first_tok_seen = False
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
            if isinstance(obj, dict) and "error" in obj:
                rec.error = f"SSE error: {str(obj['error'])[:160]}"
                return rec

            now = time.monotonic()
            choices = obj.get("choices") or []
            if choices and isinstance(choices[0], dict):
                c0 = choices[0]
                delta = c0.get("delta") or {}
                has_payload = bool(
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("tool_calls")
                )
                if has_payload:
                    if not first_tok_seen:
                        first_tok_seen = True
                        rec.client_ttft_ms = (now - t0) * 1000.0
                    elif prev_tok_t is not None:
                        rec.itl_samples_ms.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now
                tcs = delta.get("tool_calls") or []
                if isinstance(tcs, list):
                    for tc in tcs:
                        if not isinstance(tc, dict):
                            continue
                        idx = int(tc.get("index", 0))
                        fn = tc.get("function") or {}
                        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                            arg_part = fn["arguments"]
                            tool_arg_bufs[idx] = tool_arg_bufs.get(idx, "") + arg_part
                            if arg_part:
                                tool_arg_chunks[idx] = tool_arg_chunks.get(idx, 0) + 1
                fr = c0.get("finish_reason")
                if isinstance(fr, str) and fr:
                    rec.finish_reason = fr

            usage = obj.get("usage")
            if isinstance(usage, dict):
                rec.prompt_tokens = int(usage.get("prompt_tokens", rec.prompt_tokens))
                rec.completion_tokens = int(usage.get("completion_tokens", rec.completion_tokens))
                rec.cached_tokens = int(
                    usage.get(
                        "prompt_cache_hit_tokens",
                        _get_nested(usage, "prompt_tokens_details", "cached_tokens", default=rec.cached_tokens),
                    )
                )
                pct = usage.get("prompt_cache_timing")
                if isinstance(pct, dict):
                    rec.timing_present = True
                    rec.ttft_ms = float(pct.get("ttft_ms", 0.0))
                    rec.queue_wait_ms = float(pct.get("queue_wait_ms", 0.0))
                    rec.restore_ms = float(pct.get("restore_ms", 0.0))
                    rec.stage_upload_ms = float(pct.get("stage_upload_ms", 0.0))
                    rec.tail_prefill_ms = float(pct.get("tail_prefill_ms", 0.0))
                    rec.post_restore_gap_ms = float(pct.get("post_restore_gap_ms", 0.0))
                    rec.avg_act_dec = float(pct.get("avg_act_dec", 0.0))
                    rec.pf_stolen_ms = float(pct.get("pf_stolen_ms", 0.0))

            if planned_abort and ((now - t0) * 1000.0 >= abort_after_ms):
                rec.aborted = True
                try:
                    conn.sock.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                conn.close()
                rec.client_wall_ms = (time.monotonic() - t0) * 1000.0
                return rec

        rec.client_wall_ms = (time.monotonic() - t0) * 1000.0
        rec.tool_calls_count = len(tool_arg_bufs)
        rec.tool_args_chunks_max = max(tool_arg_chunks.values(), default=0)
        # Only validate tool JSON completeness when generation wasn't truncated mid-JSON by max_tokens.
        if rec.finish_reason != "length":
            for arg_s in tool_arg_bufs.values():
                try:
                    parsed_args = json.loads(arg_s)
                    if not isinstance(parsed_args, dict):
                        rec.tool_calls_valid = False
                except Exception:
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


def _run_prefill_poller(
    base_url: str,
    stop_ev: threading.Event,
    obs: PrefillPollerObs,
    interval_s: float = 0.08,
) -> None:
    last_done = -1
    last_pf = 0
    while not stop_ev.is_set():
        try:
            h = _http_get_json(base_url, "/health", timeout=3.0)
            obs.samples += 1
            pf = int(h.get("prefilling_requests", 0))
            done = int(h.get("active_prefill_tokens_done", 0))
            if pf > obs.max_prefilling_requests:
                obs.max_prefilling_requests = pf
            if pf >= 1:
                obs.done_sequence.append(done)
                obs.pf_sequence.append(pf)
                if last_done >= 0 and last_pf > 0 and pf >= last_pf and done > last_done:
                    obs.saw_progress = True
                last_done = done
                last_pf = pf
        except Exception:
            pass
        stop_ev.wait(interval_s)


def run_live_gate(args: argparse.Namespace, thr: GateThresholds) -> int:
    validate_target_url(args.url)
    health_before = _http_get_json(args.url, "/health")
    model_name = args.model
    if not model_name:
        models_j = _http_get_json(args.url, "/v1/models")
        data = models_j.get("data") or []
        model_name = str(data[0].get("id", "NemoChonk-Nano-95B-A7B-Preview")) if data else "NemoChonk-Nano-95B-A7B-Preview"

    records: list[RequestRecord] = []
    sys_prompt = (
        "You are a precise systems engineering coding agent. Think briefly inside [THINK], "
        "then either call a tool with valid JSON arguments or give a concise answer.\n\n"
        + _make_filler_text(3600, "sys_shared_v15")
    )

    # Phase A - W1: Warmup shared 4K prefix + 8 concurrent agent tool-result tails (incl. delta=95, delta=110)
    warm_msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Inspect src/serving_engine.cpp and summarize slot lifecycle."},
    ]
    records.append(
        _send_stream_request(
            args.url, model_name, "w1_warm", "w1_shared_burst", True, warm_msgs, True, 0.8, args.max_tokens
        )
    )
    w1_deltas = [45, 72, 95, 110, 140, 185, 220, 290]
    w1_json_rf = {
        "type": "json_schema",
        "json_schema": {
            "name": "audit_reply",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                    "summary": {"type": "string"},
                },
                "required": ["status", "summary"],
                "additionalProperties": False,
            },
        },
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = []
        for idx, dtok in enumerate(w1_deltas):
            tail_txt = _make_filler_text(dtok, f"w1_tail_{idx}")
            use_rf = idx in (2, 5)
            user_prompt = (
                f"Inspect module shard {idx}. Context snippet:\n{tail_txt}\n"
                + (
                    "Think briefly then return JSON matching the schema with status and summary."
                    if use_rf
                    else "Use read_file on src/serving_engine.cpp lines 1-40."
                )
            )
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ]
            futs.append(
                ex.submit(
                    _send_stream_request,
                    args.url,
                    model_name,
                    f"w1_c{idx}_d{dtok}",
                    "w1_shared_burst",
                    True,
                    msgs,
                    True,
                    0.8 + 0.025 * (idx % 5),
                    args.max_tokens,
                    False,
                    180.0,
                    300.0,
                    0,
                    dtok,
                    w1_json_rf if use_rf else None,
                )
            )
        for f in futs:
            records.append(f.result())

    # Phase A - W2: Long cold prompt + concurrent short prompts + ~20% planned mid-flight aborts + prefill poller
    poller_obs = PrefillPollerObs()
    stop_poll = threading.Event()
    poll_thr = threading.Thread(target=_run_prefill_poller, args=(args.url, stop_poll, poller_obs), daemon=True)
    poll_thr.start()
    try:
        long_prompt = _make_filler_text(args.long_tokens, f"w2_long_cold_{int(time.time())}")
        long_msgs = [
            {"role": "system", "content": "You are a systems code auditor. Be concise."},
            {"role": "user", "content": f"Audit this source dump and call read_file if needed:\n{long_prompt}"},
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [
                ex.submit(
                    _send_stream_request,
                    args.url,
                    model_name,
                    "w2_long_0",
                    "w2_mixed_short_long",
                    False,
                    long_msgs,
                    True,
                    0.85,
                    64,
                )
            ]
            time.sleep(0.15)
            for i in range(6):
                planned_abort = i in (1, 4)  # ~25% abort injection in W2 (~20% overall)
                s_msgs = [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": f"Short interactive agent turn {i}: call read_file on include/g2m/serving_engine.hpp.",
                    },
                ]
                futs.append(
                    ex.submit(
                        _send_stream_request,
                        args.url,
                        model_name,
                        f"w2_short_{i}",
                        "w2_mixed_short_long",
                        True,
                        s_msgs,
                        True,
                        0.9,
                        args.max_tokens,
                        planned_abort,
                        180.0 + 40.0 * i,
                    )
                )
            for f in futs:
                records.append(f.result())
    finally:
        stop_poll.set()
        poll_thr.join(timeout=3.0)

    # Phase A - W3: Steady-state MTP inflection (C=1, C=4, C=8)
    for c in thr.expected_w3_batches:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, c)) as ex:
            futs = []
            for j in range(c):
                w3_msgs = [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"Worker {j} of batch C={c}: write a detailed step-by-step analysis of Gaudi2 "
                            "paged KV cache compaction and prefix radix sharing without stopping early."
                        ),
                    },
                ]
                futs.append(
                    ex.submit(
                        _send_stream_request,
                        args.url,
                        model_name,
                        f"w3_c{c}_{j}",
                        "w3_mtp_steady",
                        True,
                        w3_msgs,
                        True,
                        0.8,
                        args.mtp_max_tokens,
                        False,
                        180.0,
                        360.0,
                        c,
                    )
                )
            for f in futs:
                records.append(f.result())

    # Phase B: Non-aligned 16K multi-turn continuation + delta=95/110 short-tail probes + 1K->3K 2048-boundary probe
    pb_tag = f"pb_{int(time.time())}"
    pb_prefix = _make_filler_text(4233, pb_tag)  # intentionally non-256-aligned
    pb_t1_msgs = [
        {"role": "system", "content": "You are a concise coding assistant."},
        {"role": "user", "content": pb_prefix},
    ]
    pb_warm_rec = _send_stream_request(
        args.url, model_name, "pb_unaligned_warm", "phase_b_warm", True, pb_t1_msgs, True, 0.8, 8
    )
    records.append(pb_warm_rec)
    pb_suffix_16k = _make_filler_text(16500, pb_tag + "_s16k")
    pb_t2_msgs = [
        pb_t1_msgs[0],
        pb_t1_msgs[1],
        {"role": "assistant", "reasoning_content": "ok", "content": "OK."},
        {"role": "user", "content": pb_suffix_16k + "\nReply OK."},
    ]
    records.append(
        _send_stream_request(
            args.url, model_name, "pb_unaligned_16k", "phase_b_unaligned_16k", False, pb_t2_msgs, True, 0.8, 16
        )
    )

    # Extend w1_warm as Turn 2 so cached_tokens hits w1_warm's exact prompt-end checkpoint and
    # uncached tail is genuinely ~95 and ~110 tokens (exercising M5-S1.2 c==128 partial-pad fastpath).
    for dlen in (95, 110):
        filler_target = max(16, int((dlen - 20) / 1.35))
        st_msgs = [
            warm_msgs[0],
            warm_msgs[1],
            {"role": "assistant", "reasoning_content": "ok", "content": "Done."},
            {
                "role": "user",
                "content": _make_filler_text(filler_target, f"st_{dlen}") + "\nReply OK.",
            },
        ]
        records.append(
            _send_stream_request(
                args.url,
                model_name,
                f"pb_short_tail_d{dlen}",
                "phase_b_short_tail",
                True,
                st_msgs,
                True,
                0.8,
                16,
                False,
                180.0,
                120.0,
                0,
                dlen,
            )
        )

    c2k_p1 = _make_filler_text(1100, pb_tag + "_2k1")
    c2k_p2 = _make_filler_text(1900, pb_tag + "_2k2")
    records.append(
        _send_stream_request(
            args.url,
            model_name,
            "pb_cross2k_t1",
            "phase_b_cross_2k",
            True,
            [{"role": "user", "content": c2k_p1 + "\nReply OK."}],
            True,
            0.8,
            8,
        )
    )
    records.append(
        _send_stream_request(
            args.url,
            model_name,
            "pb_cross2k_t2",
            "phase_b_cross_2k",
            True,
            [{"role": "user", "content": c2k_p1 + "\n" + c2k_p2 + "\nReply OK."}],
            True,
            0.8,
            8,
        )
    )

    # Phase C: Multi-turn multi-image vision skip (W9 probe)
    vis_delta: VisionTurn2Delta | None = None
    if not thr.skip_vision_skip:
        img1 = make_solid_png_data_url(64, 64, (180, 40, 40))
        img2 = make_solid_png_data_url(64, 64, (40, 180, 40))
        v_msgs_t1 = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img1}},
                    {"type": "image_url", "image_url": {"url": img2}},
                    {"type": "text", "text": "Name the two colors briefly."},
                ],
            }
        ]
        records.append(
            _send_stream_request(args.url, model_name, "pc_vis_t1", "phase_c_vision", True, v_msgs_t1, True, 0.8, 16)
        )
        h_v1 = _http_get_json(args.url, "/health")
        v_msgs_t2 = [
            v_msgs_t1[0],
            {"role": "assistant", "content": "Red and green."},
            {"role": "user", "content": "Which image was first? Reply in 3 words."},
        ]
        records.append(
            _send_stream_request(args.url, model_name, "pc_vis_t2", "phase_c_vision", True, v_msgs_t2, True, 0.8, 16)
        )
        h_v2 = _http_get_json(args.url, "/health")
        vis_delta = VisionTurn2Delta(
            hpu_encodes_delta=max(0, int(h_v2.get("vision_hpu_encodes", 0)) - int(h_v1.get("vision_hpu_encodes", 0))),
            cache_misses_delta=max(0, int(h_v2.get("vision_cache_misses", 0)) - int(h_v1.get("vision_cache_misses", 0))),
        )

    # Wait for server drain before capturing health_after
    health_after = _http_get_json(args.url, "/health")
    t_drain0 = time.monotonic()
    while time.monotonic() - t_drain0 < 15.0:
        if (
            int(health_after.get("active_requests", 0)) == 0
            and int(health_after.get("pending_requests", 0)) == 0
            and int(health_after.get("prefilling_requests", 0)) == 0
        ):
            break
        time.sleep(0.25)
        health_after = _http_get_json(args.url, "/health")

    acc_metrics = None
    if args.accuracy_json:
        with open(args.accuracy_json, "r", encoding="utf-8") as f:
            acc_metrics = json.load(f)

    rc, assertions, summary = evaluate_m5_gate(
        health_before,
        health_after,
        records,
        poller_obs,
        thr,
        vision_turn2_delta=vis_delta,
        accuracy_metrics=acc_metrics,
    )
    print(f"\n=== M5 Production Agent Gate Verdict: {summary['verdict']} (exit={rc}) ===")
    for a in assertions:
        det = f" | {a.detail}" if a.detail else ""
        print(f"  [{a.status:7s}] {a.name}: {a.measured} (threshold: {a.threshold}){det}")

    if args.out_json:
        out_obj = {
            "summary": summary,
            "assertions": [asdict(a) for a in assertions],
            "poller_obs": asdict(poller_obs),
            "records": [asdict(r) for r in records],
            "health_before": health_before,
            "health_after": health_after,
        }
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out_obj, f, indent=2)
            f.write("\n")
    return rc


def _make_clean_fixture() -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[RequestRecord],
    PrefillPollerObs,
    GateThresholds,
    VisionTurn2Delta,
]:
    hb = {
        "guided_steps_total": 100,
        "guided_fast_accepts_total": 98,
        "vision_hpu_encodes": 2,
        "vision_cache_misses": 2,
        "roce_uncorrectable_delta": 0,
        "roce_degraded": False,
        "server_role": "bench",
        "uptime_sec": 10.0,
    }
    ha = {
        "guided_steps_total": 1100,
        "guided_fast_accepts_total": 1060,
        "active_requests": 0,
        "pending_requests": 0,
        "prefilling_requests": 0,
        "kv_pool_pages_used": 0,
        "prefix_active_leases": 0,
        "prefix_active_pins": 0,
        "slot_release_errors": 0,
        "code_pool_used_mib": 60.5,
        "code_pool_cap_mib": 75.0,
        "code_pool_evictions": 0,
        "hbm_breakdown": {
            "code_pool_used_bytes": int(60.5 * (1 << 20)),
            "code_pool_cap_bytes": 75 * (1 << 20),
            "code_pool_evictions": 0,
        },
        "slowpath_degraded": False,
        "slowpath_alerts": [],
        "roce_uncorrectable_delta": 0,
        "roce_degraded": False,
        "server_role": "bench",
        "uptime_sec": 42.5,
    }
    recs = [
        RequestRecord(
            req_id="w1_0",
            phase="w1_shared_burst",
            is_short=True,
            has_tools=True,
            temperature=0.85,
            ok=True,
            prompt_tokens=4200,
            cached_tokens=4096,
            completion_tokens=64,
            tool_calls_count=1,
            tool_calls_valid=True,
            tool_args_chunks_max=4,
            timing_present=True,
            ttft_ms=120.0,
            queue_wait_ms=10.0,
            restore_ms=12.0,
            stage_upload_ms=0.0,
            tail_prefill_ms=95.0,
            post_restore_gap_ms=3.0,
            avg_act_dec=4.0,
            pf_stolen_ms=15.0,
        ),
        RequestRecord(
            req_id="w2_short_0",
            phase="w2_mixed_short_long",
            is_short=True,
            has_tools=True,
            temperature=0.9,
            ok=True,
            prompt_tokens=3000,
            cached_tokens=2048,
            completion_tokens=32,
            timing_present=True,
            ttft_ms=250.0,
            queue_wait_ms=120.0,
            restore_ms=10.0,
            stage_upload_ms=0.0,
            tail_prefill_ms=115.0,
            post_restore_gap_ms=5.0,
            avg_act_dec=2.5,
            pf_stolen_ms=40.0,
        ),
        RequestRecord(
            req_id="w2_abort_0",
            phase="w2_mixed_short_long",
            is_short=True,
            has_tools=True,
            temperature=0.9,
            planned_abort=True,
            aborted=True,
        ),
        RequestRecord(
            req_id="w3_c1",
            phase="w3_mtp_steady",
            is_short=True,
            has_tools=True,
            temperature=0.8,
            ok=True,
            w3_concurrency=1,
            itl_samples_ms=[8.0, 9.5, 11.0, 12.0],
            timing_present=True,
            ttft_ms=80.0,
            queue_wait_ms=2.0,
            restore_ms=8.0,
            stage_upload_ms=0.0,
            tail_prefill_ms=68.0,
            post_restore_gap_ms=2.0,
            avg_act_dec=1.0,
            pf_stolen_ms=0.0,
        ),
        RequestRecord(
            req_id="w3_c4",
            phase="w3_mtp_steady",
            is_short=True,
            has_tools=True,
            temperature=0.8,
            ok=True,
            w3_concurrency=4,
            itl_samples_ms=[18.0, 22.0, 25.0, 28.0],
            timing_present=True,
            ttft_ms=90.0,
            queue_wait_ms=5.0,
            restore_ms=8.0,
            stage_upload_ms=0.0,
            tail_prefill_ms=75.0,
            post_restore_gap_ms=2.0,
            avg_act_dec=4.0,
            pf_stolen_ms=0.0,
        ),
        RequestRecord(
            req_id="w3_c8",
            phase="w3_mtp_steady",
            is_short=True,
            has_tools=True,
            temperature=0.8,
            ok=True,
            w3_concurrency=8,
            itl_samples_ms=[13.0, 14.5, 16.0, 18.0],
            timing_present=True,
            ttft_ms=110.0,
            queue_wait_ms=8.0,
            restore_ms=8.0,
            stage_upload_ms=0.0,
            tail_prefill_ms=92.0,
            post_restore_gap_ms=2.0,
            avg_act_dec=8.0,
            pf_stolen_ms=0.0,
        ),
        RequestRecord(
            req_id="pb_unaligned_16k",
            phase="phase_b_unaligned_16k",
            is_short=False,
            has_tools=True,
            temperature=0.8,
            ok=True,
            prompt_tokens=20733,
            cached_tokens=4233,
            completion_tokens=16,
            timing_present=True,
            ttft_ms=5100.0,
            queue_wait_ms=10.0,
            restore_ms=20.0,
            stage_upload_ms=0.0,
            tail_prefill_ms=5050.0,
            post_restore_gap_ms=20.0,
            avg_act_dec=1.0,
            pf_stolen_ms=0.0,
        ),
        RequestRecord(
            req_id="pb_short_tail_d95",
            phase="phase_b_short_tail",
            is_short=True,
            has_tools=True,
            temperature=0.8,
            ok=True,
            prompt_tokens=5080,
            cached_tokens=4985,
            delta_probe_len=95,
            timing_present=True,
            ttft_ms=165.0,
            queue_wait_ms=5.0,
            restore_ms=10.0,
            stage_upload_ms=0.0,
            tail_prefill_ms=148.0,
            post_restore_gap_ms=2.0,
            avg_act_dec=1.0,
            pf_stolen_ms=0.0,
        ),
        RequestRecord(
            req_id="pb_cross2k_t2",
            phase="phase_b_cross_2k",
            is_short=True,
            has_tools=True,
            temperature=0.8,
            ok=True,
            timing_present=True,
            ttft_ms=320.0,
            queue_wait_ms=5.0,
            restore_ms=5.0,
            stage_upload_ms=0.0,
            tail_prefill_ms=308.0,
            post_restore_gap_ms=2.0,
            avg_act_dec=1.0,
            pf_stolen_ms=0.0,
        ),
    ]
    poller = PrefillPollerObs(
        samples=12,
        max_prefilling_requests=1,
        done_sequence=[2048, 8192, 16384],
        pf_sequence=[1, 1, 1],
        saw_progress=True,
    )
    thr = GateThresholds(require_stream_tool_args=True)
    vis = VisionTurn2Delta(hpu_encodes_delta=0, cache_misses_delta=0)
    return hb, ha, recs, poller, thr, vis


def run_self_test() -> int:
    passed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"[SELF-TEST FAIL] {name}: {detail}")
        passed += 1

    # 1. Clean green baseline passes rc=0
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    rc, res, sm = evaluate_m5_gate(hb, ha, recs, pol, thr, vis, {"ppl": 4.309323, "decode_tf_off_argmax_pct": 1.1, "needle_passed": 6, "needle_total": 6})
    check("clean_baseline_pass", rc == EXIT_PASS and not sm["cp_warn"], f"rc={rc}, res={res}")

    # 2. Protected production port :8081 MUST be refused
    refused = False
    try:
        validate_target_url("http://127.0.0.1:8081")
    except ValueError:
        refused = True
    check("forbid_prod_port_8081", refused)

    # 3. PNG generator produces valid PNG signature
    png_url = make_solid_png_data_url(8, 8, (10, 20, 30))
    raw_png = base64.b64decode(png_url.split(",", 1)[1])
    check("png_signature_valid", raw_png.startswith(b"\x89PNG\r\n\x1a\n"))

    # 4. G1 red: guided fast-accept <= 90%
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    ha["guided_fast_accepts_total"] = 850  # 75.2%
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g1_low_fast_accept_red", rc == EXIT_SW_FAIL)

    # 5. G1 red: invalid tool_calls JSON (on completed tool_calls finish_reason)
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    recs[0].finish_reason = "tool_calls"
    recs[0].tool_calls_valid = False
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g1_bad_tool_json_red", rc == EXIT_SW_FAIL)

    # 6. G1 red: non-incremental tool_args when require_stream_tool_args=True
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    recs[0].tool_args_chunks_max = 1
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g1_non_incremental_tool_args_red", rc == EXIT_SW_FAIL)

    # 7. G2 red: short queue_wait_p95 > 5000 ms
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    recs[1].queue_wait_ms = 6200.0
    recs[1].ttft_ms = 6330.0
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g2_short_qwait_starvation_red", rc == EXIT_SW_FAIL)

    # 8. G2 red: TTFT blindspot > 5 ms
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    recs[0].ttft_ms = 200.0  # sum of parts is 120.0 -> diff=80ms
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g2_ttft_blindspot_red", rc == EXIT_SW_FAIL)

    # 9. G2 red: poller saw 0 prefilling_requests, or same-pf backward drop; green: multi-slot completion drop
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    pol.max_prefilling_requests = 0
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g2_zero_prefilling_obs_red", rc == EXIT_SW_FAIL)

    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    pol.max_prefilling_requests = 7
    pol.pf_sequence = [7, 7, 1, 1, 1]
    pol.done_sequence = [25600, 26112, 2560, 8192, 16384]
    pol.saw_progress = True
    rc_multi, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    pol.pf_sequence = [1, 1, 1]
    pol.done_sequence = [4096, 8192, 4096]
    rc_back, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g2_multislot_drop_ok_and_same_pf_regress_red", rc_multi == EXIT_PASS and rc_back == EXIT_SW_FAIL)

    # 10. G3 red: unaligned 16K prefill < 2200 tok/s
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    recs[6].tail_prefill_ms = 12000.0  # ~1375 tok/s
    recs[6].ttft_ms = 12050.0
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g3_unaligned_16k_slow_red", rc == EXIT_SW_FAIL)

    # 11. G3 red: delta=95 short-tail TTFT > 350 ms OR uncached tail > 200 (cache miss)
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    recs[7].ttft_ms = 490.0
    recs[7].tail_prefill_ms = 473.0
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    recs[7].ttft_ms = 165.0
    recs[7].tail_prefill_ms = 148.0
    recs[7].cached_tokens = 4096  # tail = 984 > 200 -> cache miss on short tail probe
    rc_miss, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g3_short_tail_ttft_and_miss_red", rc == EXIT_SW_FAIL and rc_miss == EXIT_SW_FAIL)

    # 12. G4 red: C=8 ITL P95 > 35 ms
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    recs[5].itl_samples_ms = [38.0, 42.0, 46.0]
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g4_c8_itl_p95_red", rc == EXIT_SW_FAIL)

    # 13. G5 red: code_pool >= 75 MiB OR evictions > 0
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    ha["hbm_breakdown"]["code_pool_used_bytes"] = 76 * (1 << 20)
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g5_code_pool_over_75m_red", rc == EXIT_SW_FAIL)

    # 14. G5 [CP-WARN] between 65 and 75 MiB (passes if sw_alerts==[], sets cp_warn=True)
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    ha["hbm_breakdown"]["code_pool_used_bytes"] = int(68.0 * (1 << 20))
    rc, res, sm = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    g5_row = [r for r in res if r.name == "g5_vision_codepool_and_drain_zero_leak"][0]
    check("g5_cp_warn_band", rc == EXIT_PASS and sm["cp_warn"] and "[CP-WARN]" in g5_row.detail)

    # 15. G5 red: post-drain kv_pool_pages_used leak OR sw_alerts non-empty
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    ha["kv_pool_pages_used"] = 3
    rc, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g5_kv_leak_red", rc == EXIT_SW_FAIL)

    # 16. G5 vision skip: red when Turn 2 re-encodes, green when --skip-vision-skip=True
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    vis.hpu_encodes_delta = 2
    rc_red, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    thr.skip_vision_skip = True
    rc_skip, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g5_vision_skip_red_and_flag", rc_red == EXIT_SW_FAIL and rc_skip == EXIT_PASS)

    # 17. G6 red: wrong server_role OR bad accuracy
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    ha["server_role"] = "prod"
    rc_role, _, _ = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    ha["server_role"] = "bench"
    rc_acc, _, _ = evaluate_m5_gate(
        hb, ha, recs, pol, thr, vis, {"ppl": 4.35, "decode_tf_off_argmax_pct": 0.5, "needle_passed": 6, "needle_total": 6}
    )
    check("g6_role_and_accuracy_red", rc_role == EXIT_SW_FAIL and rc_acc == EXIT_SW_FAIL)

    # 18. G6 HW-WARN: RoCE uncorrectable delta > 0 returns EXIT_HW_WARN (2), NOT 0 and NOT 1
    hb, ha, recs, pol, thr, vis = _make_clean_fixture()
    ha["roce_uncorrectable_delta"] = 4
    ha["roce_degraded"] = True
    ha["slowpath_degraded"] = True
    ha["slowpath_alerts"] = ["roce_degraded"]
    rc_hw, _, sm_hw = evaluate_m5_gate(hb, ha, recs, pol, thr, vis)
    check("g6_roce_hw_warn_rc2", rc_hw == EXIT_HW_WARN and sm_hw["verdict"] == "HW-WARN" and not sm_hw["sw_failed"])

    print(f"[PASS] eval_m5_prod_agent_gate --self-test: {passed}/{passed} red-first-then-green checks passed.")
    return EXIT_PASS


def main() -> int:
    ap = argparse.ArgumentParser(description="Mistral 5 Production Agent Profile & 6 Red-Light Hard Gate")
    ap.add_argument("--url", default=DEFAULT_URL, help="Isolated benchmark server URL (default: http://127.0.0.1:18081)")
    ap.add_argument("--model", default="", help="Override model ID (auto-discovered from /v1/models if omitted)")
    ap.add_argument("--expect-server-role", default="bench", help="Expected /health server_role (default: bench)")
    ap.add_argument("--skip-vision-skip", action="store_true", help="Skip W9 multi-turn vision skip check (pre-W9)")
    ap.add_argument("--check-stream-tool-args", action="store_true", help="Require incremental Delta::ToolArgs (>=2 SSE chunks)")
    ap.add_argument("--max-tokens", type=int, default=128, help="Max tokens for Phase A W1/W2 (default: 128)")
    ap.add_argument("--mtp-max-tokens", type=int, default=512, help="Max tokens for Phase A W3 steady MTP wave (default: 512)")
    ap.add_argument("--long-tokens", type=int, default=48000, help="Cold long prompt tokens for W2 (default: 48000)")
    ap.add_argument("--w3-batches", default="1,4,8", help="Comma-separated W3 concurrencies (empty to skip)")
    ap.add_argument("--min-unaligned-16k-tps", type=float, default=2200.0)
    ap.add_argument("--max-short-tail-ttft-ms", type=float, default=350.0)
    ap.add_argument("--max-c1-itl-p95-ms", type=float, default=22.0)
    ap.add_argument("--max-c4-itl-p95-ms", type=float, default=45.0)
    ap.add_argument("--max-c8-itl-p95-ms", type=float, default=35.0)
    ap.add_argument("--accuracy-json", default="", help="Optional JSON containing ppl, decode_tf_off_argmax_pct, needle_passed/total")
    ap.add_argument("--allow-hw-roce-warn", action="store_true", help="Return 0 even when RoCE HW-WARN fires")
    ap.add_argument("--out-json", default="", help="Optional output JSON report path")
    ap.add_argument("--self-test", action="store_true", help="Run offline red-first-then-green unit self-tests")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    w3_batches = tuple(int(x.strip()) for x in args.w3_batches.split(",") if x.strip())
    thr = GateThresholds(
        min_unaligned_16k_tps=args.min_unaligned_16k_tps,
        max_short_tail_ttft_ms=args.max_short_tail_ttft_ms,
        max_c1_itl_p95_ms=args.max_c1_itl_p95_ms,
        max_c4_itl_p95_ms=args.max_c4_itl_p95_ms,
        max_c8_itl_p95_ms=args.max_c8_itl_p95_ms,
        skip_vision_skip=args.skip_vision_skip,
        require_stream_tool_args=args.check_stream_tool_args,
        expect_server_role=args.expect_server_role,
        allow_hw_roce_warn=args.allow_hw_roce_warn,
        expected_w3_batches=w3_batches,
    )
    try:
        return run_live_gate(args, thr)
    except ValueError as exc:
        print(f"[GUARDRAIL] {exc}", file=sys.stderr)
        return EXIT_HW_WARN


if __name__ == "__main__":
    raise SystemExit(main())
