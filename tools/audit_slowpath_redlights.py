#!/usr/bin/env python3
"""Offline slow-path log auditor & 6-point red-light health check for g2m_server logs.

Parses `[req #...]` lines produced by `apps/g2m_server_routes.cpp` (supports both
legacy logs without `avg_act`/`pf_stolen` and current logs with `avg_act`/`pf_stolen`,
plus optional future `dp_wave`/`dp_rank` fields).

Pure Python standard library (zero third-party dependencies, zero network/SSH).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Matches both legacy and current g2m_server_routes.cpp:155 formats:
# [req #42 stream=1] prompt=89336(cached=0) gen=4096(reason=0) ttft=8.66s dec=61.5 tok/s wall=75.29s fr=length active=2 src=none stage=1 qwait=21.2ms rst=0.0ms up=0.0ms gap=2738.6ms pf=5897.1ms [avg_act=3.40 pf_stolen=1234.5ms] [dp_wave=1 dp_rank=0]
REQ_LINE_RE = re.compile(
    r"\[req #(?P<req_id>\d+)\s+stream=(?P<stream>\d+)\]\s+"
    r"prompt=(?P<prompt>\d+)\(cached=(?P<cached>\d+)\)\s+"
    r"gen=(?P<gen>\d+)\(reason=(?P<reason>-?\d+)\)\s+"
    r"ttft=(?P<ttft_s>-?\d+(?:\.\d+)?)s\s+"
    r"dec=(?P<dec_tps>-?\d+(?:\.\d+)?)\s+tok/s\s+"
    r"wall=(?P<wall_s>-?\d+(?:\.\d+)?)s\s+"
    r"fr=(?P<fr>\S+)\s+"
    r"active=(?P<active>\d+)\s+"
    r"src=(?P<src>\S+)\s+"
    r"stage=(?P<stage>\d+)\s+"
    r"qwait=(?P<qwait_ms>-?\d+(?:\.\d+)?)ms\s+"
    r"rst=(?P<rst_ms>-?\d+(?:\.\d+)?)ms\s+"
    r"up=(?P<up_ms>-?\d+(?:\.\d+)?)ms\s+"
    r"gap=(?P<gap_ms>-?\d+(?:\.\d+)?)ms\s+"
    r"pf=(?P<pf_ms>-?\d+(?:\.\d+)?)ms"
    r"(?P<tail>.*)"
)
OPT_AVG_ACT_RE = re.compile(r"\bavg_act=(?P<val>\d+(?:\.\d+)?)")
OPT_PF_STOLEN_RE = re.compile(r"\bpf_stolen=(?P<val>\d+(?:\.\d+)?)ms")
OPT_DP_WAVE_RE = re.compile(r"\bdp_wave=(?P<val>\d+)")
OPT_DP_RANK_RE = re.compile(r"\bdp_rank=(?P<val>\d+)")
READY_RE = re.compile(r"\[g2m_server\]\s+READY\s+.*?\((?P<desc>[^)]+)\)")
CODE_POOL_RE = re.compile(r"\[dsv41\]\[CODE_POOL\].*?total=(?P<used>\d+(?:\.\d+)?)\s*MiB\s*/\s*(?P<cap>\d+(?:\.\d+)?)\s*MiB")


@dataclass
class ReqEvent:
    req_id: int
    stream: int
    prompt: int
    cached: int
    gen: int
    reason: int
    ttft_s: float
    dec_tps: float
    wall_s: float
    fr: str
    active: int
    src: str
    stage: int
    qwait_ms: float
    rst_ms: float
    up_ms: float
    gap_ms: float
    pf_ms: float
    avg_act: float | None = None
    pf_stolen_ms: float | None = None
    dp_wave: int | None = None
    dp_rank: int | None = None

    @property
    def delta(self) -> int:
        return max(0, self.prompt - self.cached)

    @property
    def pf_tps(self) -> float | None:
        if self.pf_ms <= 0.0 or self.delta <= 0:
            return None
        return self.delta / (self.pf_ms / 1000.0)

    @property
    def pf_stolen_ratio(self) -> float | None:
        if self.pf_stolen_ms is None or self.wall_s <= 0.0:
            return None
        return (self.pf_stolen_ms / 1000.0) / self.wall_s

    @property
    def valid_ttft(self) -> bool:
        return self.ttft_s >= 0.0

    @property
    def is_abort_or_zero(self) -> bool:
        return self.fr == "abort" or self.gen <= 0 or self.ttft_s < 0.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def delta_bucket(delta: int) -> str:
    if delta <= 48:
        return "0..48"
    if delta <= 128:
        return "49..128"
    if delta <= 512:
        return "129..512"
    if delta <= 4096:
        return "513..4096"
    if delta <= 16384:
        return "4097..16384"
    return ">16384"


DELTA_BUCKET_ORDER = ["0..48", "49..128", "129..512", "513..4096", "4097..16384", ">16384"]


def active_bucket(val: float) -> str:
    if val <= 1.0:
        return "0..1"
    if val <= 4.0:
        return "2..4"
    if val <= 8.0:
        return "5..8"
    if val <= 16.0:
        return "9..16"
    return "17+"


ACTIVE_BUCKET_ORDER = ["0..1", "2..4", "5..8", "9..16", "17+"]


def parse_log_text(text: str) -> tuple[list[ReqEvent], dict[str, Any]]:
    events: list[ReqEvent] = []
    meta: dict[str, Any] = {
        "ready_lines": [],
        "code_pool_peak_mib": 0.0,
        "code_pool_cap_mib": 0.0,
        "truncated_req_lines": 0,
        "dp_wave_mentions": 0,
    }
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_ready = READY_RE.search(line)
        if m_ready:
            meta["ready_lines"].append(m_ready.group("desc"))
            continue
        m_cp = CODE_POOL_RE.search(line)
        if m_cp:
            used = float(m_cp.group("used"))
            cap = float(m_cp.group("cap"))
            if used > meta["code_pool_peak_mib"]:
                meta["code_pool_peak_mib"] = used
            if cap > meta["code_pool_cap_mib"]:
                meta["code_pool_cap_mib"] = cap
            continue
        if "[req #" in line:
            m = REQ_LINE_RE.search(line)
            if not m:
                meta["truncated_req_lines"] += 1
                continue
            tail = m.group("tail") or ""
            avg_act = float(mm.group("val")) if (mm := OPT_AVG_ACT_RE.search(tail)) else None
            pf_stolen_ms = float(mm.group("val")) if (mm := OPT_PF_STOLEN_RE.search(tail)) else None
            dp_wave = int(mm.group("val")) if (mm := OPT_DP_WAVE_RE.search(tail)) else None
            dp_rank = int(mm.group("val")) if (mm := OPT_DP_RANK_RE.search(tail)) else None
            if dp_wave is not None:
                meta["dp_wave_mentions"] += 1
            events.append(
                ReqEvent(
                    req_id=int(m.group("req_id")),
                    stream=int(m.group("stream")),
                    prompt=int(m.group("prompt")),
                    cached=int(m.group("cached")),
                    gen=int(m.group("gen")),
                    reason=int(m.group("reason")),
                    ttft_s=float(m.group("ttft_s")),
                    dec_tps=float(m.group("dec_tps")),
                    wall_s=float(m.group("wall_s")),
                    fr=m.group("fr"),
                    active=int(m.group("active")),
                    src=m.group("src"),
                    stage=int(m.group("stage")),
                    qwait_ms=float(m.group("qwait_ms")),
                    rst_ms=float(m.group("rst_ms")),
                    up_ms=float(m.group("up_ms")),
                    gap_ms=float(m.group("gap_ms")),
                    pf_ms=float(m.group("pf_ms")),
                    avg_act=avg_act,
                    pf_stolen_ms=pf_stolen_ms,
                    dp_wave=dp_wave,
                    dp_rank=dp_rank,
                )
            )
    events.sort(key=lambda e: e.req_id)
    return events, meta


def summarize_group(rows: list[ReqEvent], total_n: int) -> dict[str, Any]:
    ttfts = [e.ttft_s for e in rows if e.valid_ttft]
    qwaits = [e.qwait_ms for e in rows if e.valid_ttft]
    pfs = [e.pf_ms for e in rows if e.pf_ms > 0.0]
    pf_tps_vals = [e.pf_tps for e in rows if e.pf_tps is not None]
    gaps = [e.gap_ms for e in rows if e.valid_ttft]
    decs = [e.dec_tps for e in rows if e.gen > 1 and e.dec_tps > 0.0]
    stolen_pcts = [e.pf_stolen_ratio * 100.0 for e in rows if e.pf_stolen_ratio is not None]
    return {
        "n": len(rows),
        "pct_total": round((100.0 * len(rows) / total_n) if total_n > 0 else 0.0, 1),
        "ttft_p50_s": round(percentile(ttfts, 50), 2),
        "ttft_p95_s": round(percentile(ttfts, 95), 2),
        "qwait_p50_ms": round(percentile(qwaits, 50), 1),
        "qwait_p95_ms": round(percentile(qwaits, 95), 1),
        "pf_p50_ms": round(percentile(pfs, 50), 1),
        "pf_p95_ms": round(percentile(pfs, 95), 1),
        "pf_tps_med": round(statistics.median(pf_tps_vals), 0) if pf_tps_vals else 0.0,
        "pf_tps_p10": round(percentile(pf_tps_vals, 10), 0) if pf_tps_vals else 0.0,
        "gap_p50_ms": round(percentile(gaps, 50), 1),
        "gap_p95_ms": round(percentile(gaps, 95), 1),
        "dec_tps_med": round(statistics.median(decs), 1) if decs else 0.0,
        "pf_stolen_p95_pct": round(percentile(stolen_pcts, 95), 1) if stolen_pcts else None,
    }


def build_report(events: list[ReqEvent], meta: dict[str, Any]) -> dict[str, Any]:
    total_n = len(events)
    completed = [e for e in events if e.valid_ttft and e.fr != "abort"]

    # 1. Stratified matrix: (src, stage, delta_bucket)
    strat_map: dict[tuple[str, int, str], list[ReqEvent]] = defaultdict(list)
    for e in completed:
        strat_map[(e.src, e.stage, delta_bucket(e.delta))].append(e)

    def strat_sort_key(k: tuple[str, int, str]) -> tuple[str, int, int]:
        src, stg, db = k
        return (src, stg, DELTA_BUCKET_ORDER.index(db) if db in DELTA_BUCKET_ORDER else 99)

    stratified: list[dict[str, Any]] = []
    for key in sorted(strat_map.keys(), key=strat_sort_key):
        src, stg, db = key
        row = {"src": src, "stage": stg, "delta_bucket": db}
        row.update(summarize_group(strat_map[key], len(completed)))
        stratified.append(row)

    # 2. Concurrency matrix: avg_act (if logged) else active
    has_avg_act = any(e.avg_act is not None for e in completed)
    conc_map: dict[str, list[ReqEvent]] = defaultdict(list)
    for e in completed:
        cval = e.avg_act if (e.avg_act is not None) else float(e.active)
        conc_map[active_bucket(cval)].append(e)

    concurrency_rows: list[dict[str, Any]] = []
    for b in ACTIVE_BUCKET_ORDER:
        if b in conc_map:
            row = {"bucket": b, "metric": "avg_act" if has_avg_act else "active_end"}
            row.update(summarize_group(conc_map[b], len(completed)))
            concurrency_rows.append(row)

    # 3. Six Red-Light Checks
    # RL1: delta >= 64 && pf_tps < 500 (S9 slow batch-prefill cliff)
    rl1_hits = [
        e for e in completed
        if e.delta >= 64 and e.pf_tps is not None and e.pf_tps < 500.0
    ]
    # RL2: active <= 6 && qwait > 10s (S10 HoL / rigid share stall)
    rl2_hits = [
        e for e in completed
        if (e.avg_act if e.avg_act is not None else float(e.active)) <= 6.0 and e.qwait_ms > 10000.0
    ]
    # RL3: gap > 2 * pf && delta <= 4096 (post-restore / prefill scheduling bubble)
    rl3_hits = [
        e for e in completed
        if e.delta <= 4096 and e.pf_ms >= 0.0 and e.gap_ms > 2.0 * e.pf_ms
    ]
    rl3_material = [e for e in rl3_hits if e.gap_ms >= 200.0]

    # RL4: pf_stolen / wall > 45% (S12 decode stealing)
    stolen_samples = [e for e in completed if e.pf_stolen_ratio is not None]
    rl4_hits = [e for e in stolen_samples if e.pf_stolen_ratio is not None and e.pf_stolen_ratio > 0.45]

    # RL5: DP skew / parallel wave hit rate
    rank_counts: dict[int, int] = defaultdict(int)
    wave_counts: dict[int, int] = defaultdict(int)
    for e in completed:
        if e.dp_rank is not None:
            rank_counts[e.dp_rank] += 1
        if e.dp_wave is not None:
            wave_counts[e.dp_wave] += 1
    if rank_counts:
        mx = max(rank_counts.values())
        mn = min(rank_counts.values())
        skew_ratio = (mx / mn) if mn > 0 else float("inf")
        dp_status = "RED" if (mx - mn >= 4 and skew_ratio >= 1.5) else "GREEN"
        rl5 = {
            "id": "RL5_DP_SKEW_OR_WAVE_HIT",
            "status": dp_status,
            "count": mx - mn,
            "total": len(completed),
            "detail": f"rank_dist={dict(sorted(rank_counts.items()))}, wave_hits={sum(1 for e in completed if (e.dp_wave or 0) > 0)}/{len(completed)}, skew_ratio={skew_ratio:.2f}",
            "sample_req_ids": [],
        }
    else:
        rl5 = {
            "id": "RL5_DP_SKEW_OR_WAVE_HIT",
            "status": "NO_TELEMETRY",
            "count": 0,
            "total": 0,
            "detail": "log contains no dp_rank=/dp_wave= fields (expected on 4c TP4 or pre-W4.9 logs)",
            "sample_req_ids": [],
        }

    # RL6: abort / 0-gen / hang (wall > 300s or ttft < 0)
    abort_reqs = [e for e in events if e.fr == "abort"]
    zerogen_reqs = [e for e in events if e.gen <= 0]
    hang_reqs = [e for e in events if e.wall_s > 300.0 or e.ttft_s < 0.0]
    rl6_union = {e.req_id: e for e in (abort_reqs + zerogen_reqs + hang_reqs)}

    def rl_entry(
        rl_id: str,
        triggered: bool,
        hits: list[ReqEvent],
        total: int,
        detail: str,
        status_override: str | None = None,
    ) -> dict[str, Any]:
        return {
            "id": rl_id,
            "status": status_override if status_override else ("RED" if triggered else "GREEN"),
            "count": len(hits),
            "total": total,
            "pct": round((100.0 * len(hits) / total) if total > 0 else 0.0, 1),
            "detail": detail,
            "sample_req_ids": [e.req_id for e in hits[:8]],
        }

    redlights = [
        rl_entry(
            "RL1_S9_SLOW_SHORT_PREFILL",
            len(rl1_hits) > 0,
            rl1_hits,
            len(completed),
            f"delta>=64 && pf_tps<500 | min_tps={min((e.pf_tps or 0.0) for e in rl1_hits):.1f}" if rl1_hits else "delta>=64 && pf_tps<500 | none",
        ),
        rl_entry(
            "RL2_S10_LOW_ACTIVE_HIGH_QWAIT",
            len(rl2_hits) > 0,
            rl2_hits,
            len(completed),
            f"active<=6 && qwait>10s | max_qwait={max(e.qwait_ms for e in rl2_hits) / 1000.0:.2f}s" if rl2_hits else "active<=6 && qwait>10s | none",
        ),
        rl_entry(
            "RL3_GAP_DOMINATES_PREFILL",
            len(rl3_hits) > 0,
            rl3_hits,
            len(completed),
            f"gap>2*pf && delta<=4096 | material(gap>=200ms)={len(rl3_material)}, max_gap={max(e.gap_ms for e in rl3_hits):.1f}ms" if rl3_hits else "gap>2*pf && delta<=4096 | none",
        ),
        rl_entry(
            "RL4_S12_PF_STOLEN_HIGH",
            len(rl4_hits) > 0,
            rl4_hits,
            len(stolen_samples),
            (
                f"pf_stolen/wall>45% | p95={percentile([e.pf_stolen_ratio * 100.0 for e in stolen_samples if e.pf_stolen_ratio is not None], 95):.1f}%"
                if stolen_samples
                else "log contains no pf_stolen= field (pre-W3.5 log format)"
            ),
            status_override="NO_TELEMETRY" if not stolen_samples else None,
        ),
        rl5,
        rl_entry(
            "RL6_ABORT_ZEROGEN_HANG",
            len(rl6_union) > 0,
            sorted(rl6_union.values(), key=lambda x: x.req_id),
            total_n,
            f"abort={len(abort_reqs)}, gen==0={len(zerogen_reqs)}, hang(wall>300s|ttft<0)={len(hang_reqs)}",
        ),
    ]

    any_red = any(r["status"] == "RED" for r in redlights)
    return {
        "meta": meta,
        "summary": {
            "total_parsed": total_n,
            "completed_non_abort": len(completed),
            "abort_count": len(abort_reqs),
            "zero_gen_count": len(zerogen_reqs),
            "truncated_lines": meta["truncated_req_lines"],
            "has_avg_act": has_avg_act,
            "has_pf_stolen": len(stolen_samples) > 0,
            "any_red": any_red,
        },
        "stratified_matrix": stratified,
        "concurrency_matrix": concurrency_rows,
        "redlights": redlights,
    }


def render_text(report: dict[str, Any], source: str) -> str:
    s = report["summary"]
    m = report["meta"]
    lines: list[str] = []
    lines.append(f"=== G2M-V2 Slow-Path & Red-Light Audit: {source} ===")
    if m["ready_lines"]:
        lines.append(f"READY: {m['ready_lines'][-1]}")
    if m["code_pool_cap_mib"] > 0:
        lines.append(f"CODE_POOL peak: {m['code_pool_peak_mib']:.2f} / {m['code_pool_cap_mib']:.2f} MiB")
    lines.append(
        f"Requests: total={s['total_parsed']} completed={s['completed_non_abort']} "
        f"abort={s['abort_count']} gen=0:{s['zero_gen_count']} truncated_lines={s['truncated_lines']} "
        f"avg_act_field={s['has_avg_act']} pf_stolen_field={s['has_pf_stolen']}"
    )
    lines.append("")
    lines.append("--- Stratified Matrix (src, stg, delta_bucket) [completed non-abort] ---")
    lines.append(
        f"{'src':<7} {'stg':>3} {'delta':<12} {'n':>4} {'%':>5} "
        f"{'ttft_p50':>8} {'ttft_p95':>8} {'qw_p95':>9} {'pf_p95':>9} {'pf_tps':>8} {'gap_p95':>9} {'dec_med':>7}"
    )
    for r in report["stratified_matrix"]:
        lines.append(
            f"{r['src']:<7} {r['stage']:>3} {r['delta_bucket']:<12} {r['n']:>4} {r['pct_total']:>4.1f}% "
            f"{r['ttft_p50_s']:>7.2f}s {r['ttft_p95_s']:>7.2f}s {r['qwait_p95_ms']:>7.1f}ms "
            f"{r['pf_p95_ms']:>7.1f}ms {r['pf_tps_med']:>8.0f} {r['gap_p95_ms']:>7.1f}ms {r['dec_tps_med']:>7.1f}"
        )
    lines.append("")
    lines.append("--- Concurrency Matrix ---")
    metric_lbl = "avg_act" if s["has_avg_act"] else "active_end"
    lines.append(f"{metric_lbl:<10} {'n':>4} {'%':>5} {'dec_med':>8} {'ttft_p95':>9} {'qw_p95':>9} {'stolen_p95':>10}")
    for r in report["concurrency_matrix"]:
        st_s = f"{r['pf_stolen_p95_pct']:.1f}%" if r["pf_stolen_p95_pct"] is not None else "N/A"
        lines.append(
            f"{r['bucket']:<10} {r['n']:>4} {r['pct_total']:>4.1f}% "
            f"{r['dec_tps_med']:>8.1f} {r['ttft_p95_s']:>8.2f}s {r['qwait_p95_ms']:>7.1f}ms {st_s:>10}"
        )
    lines.append("")
    lines.append("--- 6-Point Red-Light Summary ---")
    for rl in report["redlights"]:
        pct_s = f" ({rl.get('pct', 0.0):.1f}%)" if rl["total"] > 0 else ""
        samples = f" sample={rl['sample_req_ids']}" if rl["sample_req_ids"] else ""
        lines.append(f"[{rl['status']:<12}] {rl['id']}: {rl['count']}/{rl['total']}{pct_s} | {rl['detail']}{samples}")
    return "\n".join(lines)


def run_self_test() -> int:
    sample_log = "\n".join([
        "[g2m_server] READY on http://0.0.0.0:8081 (4-card TP4xEP4, max_conc=16)",
        "[dsv41][CODE_POOL] bucket=B16 phase=ctx cb=3 delta=+5404.5 KiB (total=79.66 MiB / 85.00 MiB)",
        # RL1 (S9): delta=256, pf=4000ms -> 64 tok/s (<500), also RL3: gap=9000 > 2*4000
        "[req #1 stream=1] prompt=10256(cached=10000) gen=100(reason=20) ttft=13.50s dec=60.0 tok/s wall=15.17s fr=tool_calls active=2 src=parked stage=0 qwait=500.0ms rst=0.0ms up=0.0ms gap=9000.0ms pf=4000.0ms avg_act=2.50 pf_stolen=2000.0ms dp_rank=0 dp_wave=0",
        # RL2 (S10): active=4 <= 6, qwait=25500ms > 10s, plus RL4: pf_stolen/wall = 20000/40000 = 50%
        "[req #2 stream=1] prompt=20000(cached=16000) gen=300(reason=50) ttft=27.00s dec=38.0 tok/s wall=40.00s fr=stop active=4 src=radix stage=0 qwait=25500.0ms rst=10.0ms up=0.0ms gap=200.0ms pf=1290.0ms avg_act=4.00 pf_stolen=20000.0ms dp_rank=0 dp_wave=1",
        # Healthy fast request on dp_rank=1
        "[req #3 stream=1] prompt=64000(cached=60000) gen=200(reason=10) ttft=0.50s dec=90.0 tok/s wall=3.00s fr=stop active=1 src=parked stage=1 qwait=10.0ms rst=0.0ms up=5.0ms gap=10.0ms pf=475.0ms avg_act=1.00 pf_stolen=100.0ms dp_rank=1 dp_wave=1",
        # RL6: abort with gen=0 and ttft=-1.00s
        "[req #4 stream=1] prompt=50000(cached=0) gen=0(reason=0) ttft=-1.00s dec=0.0 tok/s wall=95.00s fr=abort active=3 src=none stage=0 qwait=0.0ms rst=0.0ms up=0.0ms gap=0.0ms pf=0.0ms",
        # Legacy line (no avg_act / pf_stolen) + dp_rank skew (add 4 more on rank=0)
        "[req #5 stream=1] prompt=2000(cached=1024) gen=50(reason=0) ttft=0.30s dec=70.0 tok/s wall=1.00s fr=stop active=2 src=radix stage=0 qwait=10.0ms rst=2.0ms up=0.0ms gap=5.0ms pf=283.0ms dp_rank=0 dp_wave=1",
        "[req #6 stream=1] prompt=2000(cached=1024) gen=50(reason=0) ttft=0.30s dec=70.0 tok/s wall=1.00s fr=stop active=2 src=radix stage=0 qwait=10.0ms rst=2.0ms up=0.0ms gap=5.0ms pf=283.0ms dp_rank=0 dp_wave=1",
        "[req #7 stream=1] prompt=2000(cached=1024) gen=50(reason=0) ttft=0.30s dec=70.0 tok/s wall=1.00s fr=stop active=2 src=radix stage=0 qwait=10.0ms rst=2.0ms up=0.0ms gap=5.0ms pf=283.0ms dp_rank=0 dp_wave=1",
        "[req #8 stream=1] prompt=2000(cached=1024) gen=50(reason=0) ttft=0.30s dec=70.0 tok/s wall=1.00s fr=stop active=2 src=radix stage=0 qwait=10.0ms rst=2.0ms up=0.0ms gap=5.0ms pf=283.0ms dp_rank=0 dp_wave=1",
    ])
    events, meta = parse_log_text(sample_log)
    assert len(events) == 8, f"expected 8 events, got {len(events)}"
    assert abs(meta["code_pool_peak_mib"] - 79.66) < 1e-6
    report = build_report(events, meta)
    by_id = {r["id"]: r for r in report["redlights"]}
    assert by_id["RL1_S9_SLOW_SHORT_PREFILL"]["status"] == "RED" and by_id["RL1_S9_SLOW_SHORT_PREFILL"]["sample_req_ids"] == [1]
    assert by_id["RL2_S10_LOW_ACTIVE_HIGH_QWAIT"]["status"] == "RED" and by_id["RL2_S10_LOW_ACTIVE_HIGH_QWAIT"]["sample_req_ids"] == [2]
    assert by_id["RL3_GAP_DOMINATES_PREFILL"]["status"] == "RED" and 1 in by_id["RL3_GAP_DOMINATES_PREFILL"]["sample_req_ids"]
    assert by_id["RL4_S12_PF_STOLEN_HIGH"]["status"] == "RED" and by_id["RL4_S12_PF_STOLEN_HIGH"]["sample_req_ids"] == [2]
    assert by_id["RL5_DP_SKEW_OR_WAVE_HIT"]["status"] == "RED", by_id["RL5_DP_SKEW_OR_WAVE_HIT"]
    assert by_id["RL6_ABORT_ZEROGEN_HANG"]["status"] == "RED" and by_id["RL6_ABORT_ZEROGEN_HANG"]["sample_req_ids"] == [4]

    # Verify truncated trailing line is counted cleanly without crashing
    events2, meta2 = parse_log_text("[req #9 stream=1] prompt=10(cached=0) gen=0(reason=0) ttft=-1.00s dec=0.0 tok/s wall=1.0s fr=abort active=0 src=none stage=0 qwait=0.0ms rst=0.0ms up=0.0ms gap")
    assert len(events2) == 0 and meta2["truncated_req_lines"] == 1

    # Verify legacy log without pf_stolen/dp_rank yields NO_TELEMETRY (never false GREEN)
    legacy_ev, legacy_meta = parse_log_text(
        "[req #1 stream=1] prompt=1000(cached=500) gen=10(reason=0) ttft=0.20s dec=80.0 tok/s wall=0.35s fr=stop active=1 src=radix stage=0 qwait=5.0ms rst=1.0ms up=0.0ms gap=2.0ms pf=100.0ms"
    )
    leg_rep = build_report(legacy_ev, legacy_meta)
    leg_rl = {r["id"]: r for r in leg_rep["redlights"]}
    assert leg_rl["RL4_S12_PF_STOLEN_HIGH"]["status"] == "NO_TELEMETRY"
    assert leg_rl["RL5_DP_SKEW_OR_WAVE_HIT"]["status"] == "NO_TELEMETRY"
    assert leg_rl["RL1_S9_SLOW_SHORT_PREFILL"]["status"] == "GREEN"

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(report, tf)
        tmp_path = Path(tf.name)
    try:
        loaded = json.loads(tmp_path.read_text(encoding="utf-8"))
        assert loaded["summary"]["total_parsed"] == 8
    finally:
        tmp_path.unlink(missing_ok=True)

    print("[self-test] PASS: all 6 red-light predicates, legacy NO_TELEMETRY guards, truncation handling, and JSON export verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit g2m_server [req #...] logs with stratified matrix & 6 red-light checks.")
    ap.add_argument("log_file", nargs="?", help="Path to g2m_server log file (UTF-8).")
    ap.add_argument("--json-out", default="", help="Optional path to write structured JSON report.")
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any red light triggers.")
    ap.add_argument("--self-test", action="store_true", help="Run pure local unit self-test and exit.")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.log_file:
        ap.error("log_file is required unless --self-test is passed")

    path = Path(args.log_file)
    text = path.read_text(encoding="utf-8", errors="replace")
    events, meta = parse_log_text(text)
    report = build_report(events, meta)
    print(render_text(report, str(path)))
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[audit] JSON written to {out_p}")
    if args.strict and report["summary"]["any_red"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
