#!/usr/bin/env python3
"""Phase P9-1 General HTTP C1 Streaming Throughput & Quality Gate (pure Python 3 stdlib).

Measures single-stream (C1) SSE generation throughput across diverse general prompts
(coding, systems architecture, algorithms, technical prose, structured explanation)
with temperature=0.0 and max_tokens=256, reporting:
  - Per-prompt & aggregate Decode tok/s (token-to-token streaming window after TTFT)
  - Per-prompt & aggregate E2E tok/s (including HTTP + prefill TTFT)
  - TTFT, ITL p50 / p95, server /health avg_tok_per_step delta, anti-repetition check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any


PROMPTS: list[tuple[str, str]] = [
    (
        "coding_lru",
        "Write a clean, production-grade thread-safe LRU cache in Python with O(1) get/put "
        "using a doubly linked list and hash map, including type annotations and brief usage examples.",
    ),
    (
        "systems_ring",
        "Explain how a lock-free single-producer single-consumer (SPSC) ring buffer works in C++20, "
        "covering memory_order_acquire/release semantics, cache-line padding against false sharing, "
        "and wrap-around index arithmetic.",
    ),
    (
        "algo_dijkstra",
        "Write a complete C++ implementation of Dijkstra's shortest path algorithm using a binary "
        "min-heap priority queue, explain its time and space complexity, and discuss why negative edges break it.",
    ),
    (
        "arch_kv",
        "Write a concise technical overview of paged KV cache management and speculative decoding "
        "verification in modern LLM inference engines, explaining how batching and memory bandwidth interact.",
    ),
    (
        "sql_window",
        "Provide 4 practical PostgreSQL window function query examples (ROW_NUMBER, RANK, moving average, "
        "and LAG/LEAD) on an orders table with schema (order_id, customer_id, created_at, amount_cents).",
    ),
]


def http_json(base_url: str, path: str, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(base_url.rstrip("/") + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def has_severe_repetition(text: str) -> bool:
    if len(text) < 120:
        return False
    tail = text[-120:]
    for n in (12, 20):
        chunk = tail[-n:]
        if chunk.strip() and tail.count(chunk) >= 5:
            return True
    return False


def run_c1_stream(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float = 180.0) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")

    h0 = http_json(base_url, "/health")
    tok0 = int(h0.get("total_gen_tokens", 0))
    step0 = int(h0.get("total_decode_steps", 0))

    t0 = time.perf_counter()
    first_t: float | None = None
    chunk_times: list[float] = []
    parts: list[str] = []
    finish_reason: str | None = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            ch0 = (ev.get("choices") or [{}])[0]
            if ch0.get("finish_reason") is not None:
                finish_reason = str(ch0["finish_reason"])
            delta = ch0.get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            now = time.perf_counter()
            if txt:
                if first_t is None:
                    first_t = now
                chunk_times.append(now)
                parts.append(txt)
    t_end = time.perf_counter()

    h1 = http_json(base_url, "/health")
    gen_toks = int(h1.get("total_gen_tokens", 0)) - tok0
    gen_steps = int(h1.get("total_decode_steps", 0)) - step0
    wall_s = t_end - t0
    ttft_s = (first_t - t0) if first_t is not None else wall_s
    decode_s = max(1e-4, (t_end - first_t) if first_t is not None else wall_s)
    # First token is produced during prefill; remaining (gen_toks - 1) tokens are decode
    dec_toks = max(1, gen_toks - 1)
    decode_tps = dec_toks / decode_s
    e2e_tps = gen_toks / max(1e-4, wall_s)
    itls_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    text = "".join(parts)
    rep = has_severe_repetition(text)
    return {
        "gen_tokens": gen_toks,
        "decode_steps": gen_steps,
        "tok_per_step": round(gen_toks / max(1, gen_steps), 3),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "wall_s": round(wall_s, 3),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(decode_tps, 1),
        "e2e_tok_s": round(e2e_tps, 1),
        "itl_p50_ms": round(statistics.median(itls_ms), 2) if itls_ms else 0.0,
        "itl_p95_ms": round(sorted(itls_ms)[int(0.95 * (len(itls_ms) - 1))], 2) if itls_ms else 0.0,
        "finish_reason": finish_reason,
        "rep_loop": rep,
        "ok": gen_toks >= max(16, max_tokens // 4) and not rep and finish_reason in ("stop", "length"),
    }


def evaluate_relative_regression(
    agg_decode: float,
    agg_e2e: float,
    baseline: dict[str, Any],
    max_rel_regression_pct: float,
) -> dict[str, Any]:
    base_dec = float(baseline.get("agg_decode_tok_s", 0.0))
    base_e2e = float(baseline.get("agg_e2e_tok_s", 0.0))
    dec_delta_pct = ((agg_decode - base_dec) / base_dec * 100.0) if base_dec > 0.0 else 0.0
    e2e_delta_pct = ((agg_e2e - base_e2e) / base_e2e * 100.0) if base_e2e > 0.0 else 0.0
    dec_ok = (base_dec <= 0.0) or (dec_delta_pct >= -max_rel_regression_pct)
    e2e_ok = (base_e2e <= 0.0) or (e2e_delta_pct >= -max_rel_regression_pct)
    return {
        "passed": dec_ok and e2e_ok,
        "max_rel_regression_pct": max_rel_regression_pct,
        "baseline_decode_tok_s": base_dec,
        "baseline_e2e_tok_s": base_e2e,
        "decode_delta_pct": round(dec_delta_pct, 2),
        "e2e_delta_pct": round(e2e_delta_pct, 2),
        "decode_ok": dec_ok,
        "e2e_ok": e2e_ok,
    }


def _sha256_file(path: str | None) -> str | None:
    if not path:
        return None
    p = pathlib.Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_fingerprint_4tuple(health: dict[str, Any], baseline_path: str | None) -> dict[str, Any]:
    manifest = health.get("effective_manifest") if isinstance(health.get("effective_manifest"), dict) else {}
    return {
        "commit": str(manifest.get("git_commit", "unknown")),
        "weight_artifact": {
            "weight_dir": str(manifest.get("weight_dir", "")),
            "ckpt_dir": str(manifest.get("ckpt_dir", "")),
            "weight_fingerprint": str(manifest.get("weight_fingerprint", "")),
        },
        "oracle": {
            "path": baseline_path or "",
            "sha256": _sha256_file(baseline_path),
        },
        "effective_manifest": manifest,
        "effective_manifest_sha256": _canonical_sha256(manifest),
    }


def run_self_test() -> int:
    base = {"agg_decode_tok_s": 180.0, "agg_e2e_tok_s": 168.0}
    r1 = evaluate_relative_regression(175.0, 168.0, base, 2.0)  # -2.78% decode -> FAIL
    assert not r1["passed"] and not r1["decode_ok"]
    print(f"  [PASS] self-test 1: decode {r1['decode_delta_pct']:+.2f}% -> RED")
    r2 = evaluate_relative_regression(180.0, 163.5, base, 2.0)  # -2.68% e2e -> FAIL
    assert not r2["passed"] and not r2["e2e_ok"]
    print(f"  [PASS] self-test 2: e2e {r2['e2e_delta_pct']:+.2f}% -> RED")
    r3 = evaluate_relative_regression(177.0, 165.0, base, 2.0)  # -1.67% / -1.79% -> PASS
    assert r3["passed"]
    print(f"  [PASS] self-test 3: within -2% ({r3['decode_delta_pct']:+.2f}%/{r3['e2e_delta_pct']:+.2f}%) -> GREEN")
    r4 = evaluate_relative_regression(186.0, 173.7, base, 2.0)  # +3.33% / +3.39% -> PASS
    assert r4["passed"]
    print(f"  [PASS] self-test 4: faster ({r4['decode_delta_pct']:+.2f}%/{r4['e2e_delta_pct']:+.2f}%) -> GREEN")
    fp = build_fingerprint_4tuple(
        {"effective_manifest": {"git_commit": "abc1234", "weight_dir": "/w", "ckpt_dir": "/c", "weight_fingerprint": "fp1"}},
        None,
    )
    assert fp["commit"] == "abc1234" and len(fp["effective_manifest_sha256"]) == 64
    assert set(fp.keys()) >= {"commit", "weight_artifact", "oracle", "effective_manifest", "effective_manifest_sha256"}
    print("  [PASS] self-test 5: fingerprint_4tuple schema & canonical sha256 -> GREEN")
    print("[ALL PASS] eval_c1_serving.py --self-test (5/5 cases verified!)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase P9-1 General HTTP C1 SSE Streaming Benchmark & Gate")
    ap.add_argument("--self-test", action="store_true", help="Run offline relative-regression gate self-tests")
    ap.add_argument("--url", default="", help="Base URL of g2m_server, e.g. http://127.0.0.1:8082")
    ap.add_argument("--max-tokens", type=int, default=256, help="Tokens per prompt (default 256)")
    ap.add_argument("--min-tok-s", type=float, default=200.0, help="Target HTTP C1 decode tok/s threshold (default 200.0)")
    ap.add_argument("--baseline-json", default="", help="Optional baseline C1 report JSON for relative-regression gate")
    ap.add_argument("--max-rel-regression-pct", type=float, default=2.0,
                    help="Max allowed relative regression vs --baseline-json in percent (default 2.0)")
    ap.add_argument("--out", default="/tmp/p9_c1_serving.json", help="Output JSON path")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.url:
        ap.error("--url is required unless --self-test is specified")

    models = http_json(args.url, "/v1/models")
    model = models["data"][0]["id"]
    health_snap = http_json(args.url, "/health")

    # 1 short warmup request so lazy C1 DSpark plans are built before timing
    _ = run_c1_stream(args.url, model, "Say hello in one sentence.", 32)

    rows = []
    tot_dec_toks = 0
    tot_dec_s = 0.0
    tot_gen_toks = 0
    tot_wall_s = 0.0
    tot_steps = 0
    for name, prompt in PROMPTS:
        r = run_c1_stream(args.url, model, prompt, args.max_tokens)
        r["name"] = name
        rows.append(r)
        tot_dec_toks += max(1, r["gen_tokens"] - 1)
        tot_dec_s += r["decode_s"]
        tot_gen_toks += r["gen_tokens"]
        tot_wall_s += r["wall_s"]
        tot_steps += r["decode_steps"]
        print(
            f"[C1 {name:14s}] tok={r['gen_tokens']:3d} steps={r['decode_steps']:2d} ({r['tok_per_step']:.2f}/step) "
            f"ttft={r['ttft_ms']:6.1f}ms | Decode={r['decode_tok_s']:6.1f} tok/s | E2E={r['e2e_tok_s']:6.1f} tok/s "
            f"| itl_p50={r['itl_p50_ms']:4.1f}ms rep={r['rep_loop']} ok={r['ok']}",
            flush=True,
        )

    agg_decode = tot_dec_toks / max(1e-4, tot_dec_s)
    agg_e2e = tot_gen_toks / max(1e-4, tot_wall_s)
    avg_tps = tot_gen_toks / max(1, tot_steps)
    all_ok = all(r["ok"] for r in rows)
    rel_gate: dict[str, Any] | None = None
    if args.baseline_json:
        with open(args.baseline_json, "r", encoding="utf-8") as bf:
            base_obj = json.load(bf)
        rel_gate = evaluate_relative_regression(agg_decode, agg_e2e, base_obj, args.max_rel_regression_pct)
    passed = all_ok and (agg_decode >= args.min_tok_s) and (rel_gate is None or rel_gate["passed"])

    report: dict[str, Any] = {
        "model": model,
        "max_tokens": args.max_tokens,
        "min_tok_s": args.min_tok_s,
        "agg_decode_tok_s": round(agg_decode, 1),
        "agg_e2e_tok_s": round(agg_e2e, 1),
        "avg_tok_per_step": round(avg_tps, 3),
        "all_prompts_ok": all_ok,
        "passed": passed,
        "fingerprint_4tuple": build_fingerprint_4tuple(health_snap, args.baseline_json or None),
        "effective_manifest": health_snap.get("effective_manifest", {}),
        "cases": rows,
    }
    if rel_gate is not None:
        report["relative_baseline_gate"] = rel_gate
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    rel_str = ""
    if rel_gate is not None:
        rel_str = (
            f" | REL_VS_BASE(dec={rel_gate['decode_delta_pct']:+.2f}%, e2e={rel_gate['e2e_delta_pct']:+.2f}%, "
            f"lim=-{args.max_rel_regression_pct:.1f}%)={'PASS' if rel_gate['passed'] else 'FAIL'}"
        )
    print(
        f"=== HTTP C1 SUMMARY: Decode={agg_decode:.1f} tok/s | E2E={agg_e2e:.1f} tok/s "
        f"| tok/step={avg_tps:.2f} | ok={sum(r['ok'] for r in rows)}/{len(rows)} "
        f"| GATE(>={args.min_tok_s:.0f})={'PASS' if passed else 'FAIL'}{rel_str} ===",
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
