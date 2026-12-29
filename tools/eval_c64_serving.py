#!/usr/bin/env python3
"""Phase P5-4 High-Concurrency C64 (B_local=16) Serving Isolation & Throughput Gate.

Verifies under L2/L3 quality-first constraints (pure Python 3 stdlib):
  1. C64 Isolation & Arithmetic Exactness: 64 simultaneous /v1/chat/completions
     requests, verifying 64/64 unique tag + arithmetic match (0 cross-slot leak).
  2. C64 Sustained Aggregate Throughput Benchmark: 64 simultaneous long-output
     streams (max_tokens=160, T=0.0, different engineering prompts) to keep all
     B_local=16 slots saturated cleanly, measuring HTTP aggregate tok/s,
     per-user tok/s, /health avg_tok_per_step delta, and anti-repetition.
  3. Post-C64 single-stream recovery check.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any


def http_json(base_url: str, path: str, payload: dict[str, Any] | None = None,
              timeout: float = 300.0) -> tuple[int, dict[str, Any] | str, float]:
    url = base_url.rstrip("/") + path
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url, data=data, headers=headers,
        method="POST" if payload is not None else "GET",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            dt = time.perf_counter() - t0
            try:
                return resp.status, json.loads(raw), dt
            except json.JSONDecodeError:
                return resp.status, raw, dt
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        dt = time.perf_counter() - t0
        try:
            return e.code, json.loads(raw), dt
        except json.JSONDecodeError:
            return e.code, raw, dt


def get_health(base_url: str) -> dict[str, Any]:
    st, data, _ = http_json(base_url, "/health", timeout=15.0)
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"/health failed: status={st}, body={data}")
    return data


def get_metrics(base_url: str) -> dict[str, float]:
    url = base_url.rstrip("/") + "/metrics"
    req = urllib.request.Request(url, method="GET")
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        for line in raw.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    except Exception:
        pass
    return out


def telemetry_snapshot(base_url: str) -> dict[str, Any]:
    h = get_health(base_url)
    m = get_metrics(base_url)
    key_aliases: list[tuple[str, tuple[str, ...]]] = [
        ("kv_pool_free_frames", ("kv_pool_free_frames", "g2m_kv_pool_free_frames")),
        ("kv_pool_total_frames", ("kv_pool_total_frames", "g2m_kv_pool_total_frames")),
        ("admission_free_pages", ("kv_pool_admission_free_pages", "admission_free_pages", "g2m_kv_pool_admission_free_pages")),
        ("host_kv_private_bytes", ("host_kv_private_bytes", "g2m_host_kv_private_bytes")),
        ("prefix_active_leases", ("prefix_active_leases", "g2m_prefix_active_leases")),
        ("parked_slots", ("parked_slots", "g2m_parked_slots")),
        ("park_pending_slots", ("park_pending_slots", "g2m_park_pending_slots")),
        ("code_pool_evictions_total", ("code_pool_evictions_total", "g2m_code_pool_evictions_total")),
        ("cl1_fb96_steps_total", ("cl1_fb96_steps_total", "g2m_cl1_fb96_steps_total")),
        ("cl1_fb128_steps_total", ("cl1_fb128_steps_total", "g2m_cl1_fb128_steps_total")),
        ("cl1_fb128_f2_steps_total", ("cl1_fb128_f2_steps_total", "g2m_cl1_fb128_f2_steps_total")),
        ("code_pool_fb128_degraded_f2", ("code_pool_fb128_degraded_f2", "g2m_code_pool_fb128_degraded_f2")),
        ("max_concurrency", ("max_concurrency",)),
    ]
    snap: dict[str, Any] = {}
    for canonical, aliases in key_aliases:
        for ak in aliases:
            if ak in h:
                snap[canonical] = h[ak]
                break
            if ak in m:
                snap[canonical] = m[ak]
                break
    return snap


def chat_req(base_url: str, model: str, prompt: str, max_tokens: int,
             timeout: float = 300.0) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    st, data, dt = http_json(base_url, "/v1/chat/completions", body, timeout=timeout)
    if st != 200 or not isinstance(data, dict):
        return {"ok": False, "status": st, "latency_s": dt, "error": str(data)[:300]}
    ch = data["choices"][0]
    usage = data.get("usage", {})
    return {
        "ok": True,
        "status": st,
        "latency_s": dt,
        "text": ch.get("message", {}).get("content", "") or "",
        "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
    }


def stream_chat_req(base_url: str, model: str, prompt: str, max_tokens: int,
                    timeout: float = 600.0) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks: list[tuple[float, str]] = []
    finish_reason: str | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                ch0 = (obj.get("choices") or [{}])[0]
                if ch0.get("finish_reason") is not None:
                    finish_reason = ch0.get("finish_reason")
                delta = ch0.get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                now = time.perf_counter()
                if txt:
                    if first_tok_t is None:
                        first_tok_t = now
                    chunks.append((now, txt))
            end_t = time.perf_counter()
            if first_tok_t is None:
                first_tok_t = end_t
            return {
                "ok": status == 200 and len(chunks) > 0,
                "status": status,
                "start_t": t0,
                "first_tok_t": first_tok_t,
                "end_t": end_t,
                "latency_s": end_t - t0,
                "ttft_s": first_tok_t - t0,
                "decode_s": max(1e-4, end_t - first_tok_t),
                "chunks": chunks,
                "chunk_count": len(chunks),
                "text": "".join(c for _, c in chunks),
                "finish_reason": finish_reason,
            }
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        end_t = time.perf_counter()
        return {"ok": False, "status": e.code, "latency_s": end_t - t0, "error": raw[:300]}
    except Exception as e:
        end_t = time.perf_counter()
        return {"ok": False, "status": 0, "latency_s": end_t - t0, "error": repr(e)}


def has_severe_repetition(text: str) -> bool:
    if len(text) < 120:
        return False
    tail = text[-120:]
    for n in (12, 20):
        chunk = tail[-n:]
        if chunk.strip() and tail.count(chunk) >= 5:
            return True
    return False


def run_isolation_test(base_url: str, model: str, conc: int) -> dict[str, Any]:
    print(f"\n=== [P5-4 Test 1] C{conc} Multi-Stream Slot Isolation & Exact Arithmetic ===", flush=True)
    tasks = []
    for i in range(1, conc + 1):
        ans = 17 * i + 13
        prompt = f"Compute 17 * {i} + 13 and reply with ONLY: TAG-{i:02d}={ans} (nothing else)."
        # Wait: ask model to compute without giving away the integer literal!
        prompt = f"Compute 17 * {i} + 13. Reply with ONLY: TAG-{i:02d}=<value> where <value> is the exact integer."
        tasks.append((i, ans, prompt))

    t0 = time.perf_counter()
    results: list[tuple[int, int, dict[str, Any]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
        futs = {pool.submit(chat_req, base_url, model, p, 32, 300.0): (i, ans) for (i, ans, p) in tasks}
        for fut in concurrent.futures.as_completed(futs):
            i, ans = futs[fut]
            results.append((i, ans, fut.result()))
    wall = time.perf_counter() - t0

    ok_count = 0
    bad_samples = []
    for i, ans, r in sorted(results):
        expected = f"TAG-{i:02d}={ans}"
        txt = r.get("text", "").strip()
        # Accept minor whitespace around '=' or trailing period
        matched = r.get("ok", False) and (
            expected in txt or bool(re.search(rf"TAG-{i:02d}\s*=\s*{ans}\b", txt))
        )
        if matched:
            ok_count += 1
        elif len(bad_samples) < 5:
            bad_samples.append({"i": i, "expected": expected, "got": txt[:80], "err": r.get("error")})

    passed = (conc > 0 and ok_count == conc)
    print(f"  => C{conc} isolation: {ok_count}/{conc} PASS={passed} wall={wall:.2f}s", flush=True)
    if bad_samples:
        print(f"  Bad samples: {bad_samples}", flush=True)
    return {
        "passed": passed,
        "matched": ok_count,
        "total": conc,
        "wall_s": round(wall, 3),
        "bad_samples": bad_samples,
    }


def run_throughput_test(base_url: str, model: str, conc: int, max_tokens: int) -> dict[str, Any]:
    print(f"\n=== [P5-4 Test 2] C{conc} Sustained Throughput (max_tokens={max_tokens}) ===", flush=True)
    topics = [
        "distributed consensus algorithms",
        "PCIe peer-to-peer DMA ring buffers",
        "lock-free MPMC concurrent queues",
        "HBM memory channel interleaving",
        "speculative tree attention verification",
        "RoPE positional embedding scaling",
        "FP8 block-quantized GEMM pipelines",
        "continuous batching KV slot managers",
    ]
    prompts = [
        (
            f"[Stream #{i:02d}] Write a comprehensive, well-structured technical essay on "
            f"{topics[i % len(topics)]}, specifically tailored to scenario variant #{i}. "
            f"Use clear headings and detailed explanations across at least 6 sections."
        )
        for i in range(conc)
    ]

    h0 = get_health(base_url)
    tok0 = int(h0.get("total_gen_tokens", 0))
    step0 = int(h0.get("total_decode_steps", 0))

    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [pool.submit(stream_chat_req, base_url, model, p, max_tokens, 600.0) for p in prompts]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall = time.perf_counter() - t0

    h1 = get_health(base_url)
    tok1 = int(h1.get("total_gen_tokens", 0))
    step1 = int(h1.get("total_decode_steps", 0))

    ok_reqs = [r for r in results if r.get("ok")]
    rep_loops = sum(1 for r in ok_reqs if has_severe_repetition(r["text"]))
    avg_lat = sum(r["latency_s"] for r in ok_reqs) / max(1, len(ok_reqs))
    avg_ttft = sum(r["ttft_s"] for r in ok_reqs) / max(1, len(ok_reqs))
    srv_gen_delta = tok1 - tok0
    srv_step_delta = step1 - step0
    avg_tok_per_step = srv_gen_delta / max(1, srv_step_delta)

    agg_tok_s = srv_gen_delta / max(wall, 1e-4)
    per_usr_tok_s = agg_tok_s / max(1, conc)

    # Steady-state pure-decode window across all active C64 streams
    tot_chunks = sum(r["chunk_count"] for r in ok_reqs)
    agg_decode_tok_s = agg_tok_s
    decode_win_s = wall
    decode_mode = "fallback"
    if ok_reqs and tot_chunks > 0:
        t_win0 = max(r["first_tok_t"] for r in ok_reqs)
        t_win1 = min(r["end_t"] for r in ok_reqs)
        if t_win1 > t_win0 + 1.0:
            win_chunks = sum(1 for r in ok_reqs for t_c, _ in r["chunks"] if t_win0 <= t_c <= t_win1)
            win_toks = srv_gen_delta * (win_chunks / tot_chunks)
            decode_win_s = t_win1 - t_win0
            agg_decode_tok_s = win_toks / decode_win_s
            decode_mode = "steady"
        else:
            t_min_ft = min(r["first_tok_t"] for r in ok_reqs)
            t_max_end = max(r["end_t"] for r in ok_reqs)
            decode_win_s = max(1e-4, t_max_end - t_min_ft)
            agg_decode_tok_s = srv_gen_delta / decode_win_s
            decode_mode = "span"
    per_usr_decode_tok_s = agg_decode_tok_s / max(1, conc)

    # Recovery probe after C64 burst
    rec = chat_req(base_url, model, "Reply with only the number 63.", 16, 60.0)
    rec_ok = bool(rec.get("ok") and "63" in rec.get("text", ""))

    passed = (conc > 0 and len(ok_reqs) == conc and rep_loops == 0 and rec_ok and srv_gen_delta >= conc * (max_tokens // 2))
    print(
        f"  => C{conc} SSE throughput: ok={len(ok_reqs)}/{conc} srv_gen={srv_gen_delta} wall={wall:.2f}s "
        f"(avg_ttft={avg_ttft:.2f}s) | E2E={agg_tok_s:.1f} tok/s ({per_usr_tok_s:.1f}/usr) "
        f"| Decode({decode_mode} {decode_win_s:.2f}s)={agg_decode_tok_s:.1f} tok/s ({per_usr_decode_tok_s:.1f}/usr) "
        f"| steps={srv_step_delta} tok/step={avg_tok_per_step:.2f} | loops={rep_loops} rec={rec_ok}",
        flush=True,
    )
    return {
        "passed": passed,
        "ok": len(ok_reqs),
        "total": conc,
        "wall_s": round(wall, 3),
        "avg_latency_s": round(avg_lat, 3),
        "avg_ttft_s": round(avg_ttft, 3),
        "completion_tokens": srv_gen_delta,
        "total_sse_chunks": tot_chunks,
        "agg_tok_per_s": round(agg_tok_s, 1),
        "per_user_tok_per_s": round(per_usr_tok_s, 2),
        "decode_window_mode": decode_mode,
        "decode_window_s": round(decode_win_s, 3),
        "agg_decode_tok_per_s": round(agg_decode_tok_s, 1),
        "per_user_decode_tok_per_s": round(per_usr_decode_tok_s, 2),
        "srv_gen_delta": srv_gen_delta,
        "srv_step_delta": srv_step_delta,
        "avg_tok_per_step": round(avg_tok_per_step, 3),
        "rep_loops": rep_loops,
        "recovery_ok": rec_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase P5-4 / Phase 4A W5b C64 Continuous-Batching HTTP Serving Gate")
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--concurrencies", default="",
                    help="Optional comma-separated spectrum (e.g. '1,16,32,64'); overrides --concurrency when set.")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-evictions", type=int, default=-1,
                    help="Optional hard ceiling on code_pool_evictions_total delta (-1 = disabled).")
    ap.add_argument("--verify-0leak-ttl-s", type=float, default=0.0,
                    help="Optional post-run wait (must be >= 35.0s per G2-BUG-64) to assert 0-leak frame/host/lease/parked recovery.")
    ap.add_argument("--verify-0leak-grace-s", type=float, default=5.0,
                    help="Optional post-TTL 0.5s polling grace window (default 5.0s) for LazyPark compaction boundary; strict 0-leak invariants unchanged.")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.max_tokens <= 0:
        raise SystemExit(f"FATAL: --max-tokens must be > 0 (got {args.max_tokens})")

    if args.concurrencies.strip():
        concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
        if not concs or any(c <= 0 for c in concs):
            raise SystemExit(f"FATAL: invalid --concurrencies={args.concurrencies!r}")
    else:
        if args.concurrency <= 0:
            raise SystemExit(f"FATAL: --concurrency must be > 0 (got {args.concurrency})")
        concs = [args.concurrency]

    h_before = get_health(args.url)
    t_before = telemetry_snapshot(args.url)
    model = str(h_before.get("model", "DeepSeek-V4.1-Flash"))
    max_conc = int(h_before.get("max_concurrency", 0))
    if max_conc < max(concs):
        print(f"WARNING: /health max_concurrency={max_conc} < requested max concurrency={max(concs)}", flush=True)

    spectrum: list[dict[str, Any]] = []
    all_pass = True
    for c in concs:
        iso = run_isolation_test(args.url, model, c)
        thr = run_throughput_test(args.url, model, c, args.max_tokens)
        t_cur = telemetry_snapshot(args.url)
        c_pass = bool(iso["passed"] and thr["passed"])
        all_pass = all_pass and c_pass
        spectrum.append({
            "concurrency": c,
            "isolation": iso,
            "throughput": thr,
            "telemetry": t_cur,
            "passed": c_pass,
        })

    h_after = get_health(args.url)
    t_after = telemetry_snapshot(args.url)
    evict_delta = int(t_after.get("code_pool_evictions_total", 0)) - int(t_before.get("code_pool_evictions_total", 0))
    if args.max_evictions >= 0 and evict_delta > args.max_evictions:
        print(f"  => FAIL: code_pool_evictions delta={evict_delta} > max_evictions={args.max_evictions}", flush=True)
        all_pass = False

    leak_check: dict[str, Any] | None = None
    if args.verify_0leak_ttl_s > 0.0:
        if args.verify_0leak_ttl_s < 35.0:
            print(
                f"WARNING (G2-BUG-64): --verify-0leak-ttl-s={args.verify_0leak_ttl_s:.1f}s < 35.0s "
                f"(throughput LazyPark TTL is 30.0s + 0.1s grace + <=0.5s poll); recommend >= 35.0s.",
                flush=True,
            )
        grace_s = max(0.0, float(args.verify_0leak_grace_s))
        print(
            f"\n=== [W5b 0-Leak TTL Check] Waiting {args.verify_0leak_ttl_s:.1f}s "
            f"(+{grace_s:.1f}s poll grace) for Parked TTL drain ===",
            flush=True,
        )
        time.sleep(args.verify_0leak_ttl_s)

        def _eval_0leak(snap: dict[str, Any]) -> tuple[bool, int, int, int, int, int, int, int]:
            total_f = int(snap.get("kv_pool_total_frames", t_before.get("kv_pool_total_frames", 0)))
            free_f = int(snap.get("kv_pool_free_frames", -1))
            adm_p = int(snap.get("admission_free_pages", -1))
            host_b = int(snap.get("host_kv_private_bytes", -1))
            leases = int(snap.get("prefix_active_leases", -1))
            parked = int(snap.get("parked_slots", -1))
            ppend = int(snap.get("park_pending_slots", -1))
            ok = (
                (total_f == 0 or free_f == total_f)
                and (total_f == 0 or adm_p == total_f)
                and host_b == 0
                and leases == 0
                and parked == 0
                and ppend == 0
            )
            return ok, total_f, free_f, adm_p, host_b, leases, parked, ppend

        t_ttl: dict[str, Any] = {}
        last_poll_err: Exception | None = None
        try:
            t_ttl = telemetry_snapshot(args.url)
            leak_ok, total_f, free_f, adm_p, host_b, leases, parked, ppend = _eval_0leak(t_ttl)
        except Exception as exc:
            last_poll_err = exc
            leak_ok, total_f, free_f, adm_p, host_b, leases, parked, ppend = (
                False,
                int(t_before.get("kv_pool_total_frames", 0)),
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
            )
        grace_used_s = 0.0
        if not leak_ok and grace_s > 0.0:
            grace_t0 = time.monotonic()
            grace_deadline = grace_t0 + grace_s
            while time.monotonic() < grace_deadline:
                time.sleep(min(0.5, max(0.05, grace_deadline - time.monotonic())))
                grace_used_s = round(time.monotonic() - grace_t0, 2)
                try:
                    t_ttl = telemetry_snapshot(args.url)
                    last_poll_err = None
                    leak_ok, total_f, free_f, adm_p, host_b, leases, parked, ppend = _eval_0leak(t_ttl)
                    if leak_ok:
                        break
                except Exception as exc:
                    last_poll_err = exc
        if not leak_ok and last_poll_err is not None:
            print(f"  => 0-leak telemetry poll error: {last_poll_err}", flush=True)
        leak_check = {
            "passed": leak_ok,
            "grace_used_s": grace_used_s,
            "telemetry": t_ttl,
            **({"poll_error": str(last_poll_err)} if last_poll_err is not None else {}),
        }
        all_pass = all_pass and leak_ok
        print(
            f"  => 0-leak check: free={free_f}/{total_f} adm={adm_p} host_priv={host_b} "
            f"leases={leases} parked={parked} park_pending={ppend} grace_used={grace_used_s:.2f}s "
            f"-> {'PASS' if leak_ok else 'FAIL'}",
            flush=True,
        )

    last_entry = spectrum[-1]
    report = {
        "url": args.url,
        "model": model,
        "concurrency": last_entry["concurrency"],
        "concurrencies": concs,
        "health_before": h_before,
        "telemetry_before": t_before,
        "isolation": last_entry["isolation"],
        "throughput": last_entry["throughput"],
        "spectrum": spectrum,
        "health_after": h_after,
        "telemetry_after": t_after,
        "evictions_delta": evict_delta,
        "leak_check": leak_check,
        "all_pass": all_pass,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    tag = ",".join(f"C{c}" for c in concs)
    print(f"\n=== Phase 4A W5b Serving Gate ({tag}): {'PASS' if all_pass else 'FAIL'} ===", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
