#!/usr/bin/env python3
"""R4 Mixed Workload Regression Gate:
  1) Cold L=8201 interior SWA 0->3 exact needle + DECODE-TF self-consistency
  2) Non-pow2 +9 2D sweep: L in {2057, 4105, 8201, 32777} x C in {1, 2, 4} (alternating B=1<->2<->4)
  3) Server log assertions for B=1<->2<->4 rebuild_count and code_pool MiB ceiling
  4) P5 serving gate (rag, multiturn, interleave) via tools/eval_p5_serving.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_ppl_logprob as ep  # noqa: E402


def http_get_json(base_url: str, path: str, timeout: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(base_url.rstrip("/") + path, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def tokenize_text(base_url: str, text: str) -> list[int]:
    r = ep.post_ok(
        base_url,
        "/tokenize",
        {"messages": [{"role": "user", "content": text}], "chat_template_kwargs": {"thinking": False}},
        timeout=60.0,
    )
    return [int(x) for x in r["tokens"]]


def build_exact_token_prompt(base_url: str, target_len: int, seed_ids: list[int],
                             tag: str, needle_code: str | None = None) -> list[int]:
    header = tokenize_text(
        base_url,
        f"[R4-AUDIT {tag}] Read carefully. "
        + (f"Verified checksum code={needle_code}. " if needle_code else ""),
    )
    footer = tokenize_text(
        base_url,
        (f"Repeat ONLY the exact checksum code for {tag}."
         if needle_code else f"Summarize key distributed scheduling principles concisely ({tag})."),
    )
    body_need = target_len - len(header) - len(footer)
    if body_need < 0:
        raise ValueError(f"target_len={target_len} too small for header+footer")
    body: list[int] = []
    while len(body) < body_need:
        body.extend(seed_ids)
    ids = header + body[:body_need] + footer
    assert len(ids) == target_len
    return ids


def stream_one(base_url: str, model: str, prompt_ids: list[int], max_tokens: int) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_prev = t0
    ttft_ms = 0.0
    itls_ms: list[float] = []
    chunks = []
    with urllib.request.urlopen(req, timeout=900.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            delta = obj.get("choices", [{}])[0].get("text", "")
            if not delta:
                continue
            now = time.perf_counter()
            if not chunks:
                ttft_ms = (now - t0) * 1000.0
            else:
                itls_ms.append((now - t_prev) * 1000.0)
            t_prev = now
            chunks.append(delta)
    total_s = time.perf_counter() - t0
    txt = "".join(chunks)
    gen_s = max(1e-6, total_s - ttft_ms / 1000.0)
    return {
        "ttft_ms": ttft_ms,
        "total_s": total_s,
        "decode_tps": max(0, len(chunks) - 1) / gen_s if len(chunks) > 1 else 0.0,
        "chunks": len(chunks),
        "itls_ms": itls_ms,
        "text": txt,
    }


def run_cold_8201_swa(base_url: str, model: str, seed_ids: list[int], run_tag: str) -> dict[str, Any]:
    code = f"R4SWA-{run_tag}-8201"
    # Cold unique prompt at exact L=8201 (>8192) traversing interior SWA windows 0->3
    prompt_ids = build_exact_token_prompt(base_url, 8201, seed_ids, f"COLD-{run_tag}", needle_code=code)
    t0 = time.perf_counter()
    r = ep.post_ok(
        base_url,
        "/v1/completions",
        {
            "model": model,
            "prompt": prompt_ids,
            "max_tokens": 48,
            "temperature": 0.0,
            "logprobs": 1,
            "return_tokens_as_token_ids": True,
        },
        timeout=600.0,
    )
    dt = time.perf_counter() - t0
    ch = r["choices"][0]
    text = ch.get("text", "")
    lp = ch["logprobs"]
    gen_ids = [int(x) for x in lp["token_ids"]]
    dec_lps = [float(x) for x in lp["token_logprobs"]]

    pl = ep.score_prompt_logprobs(base_url, model, prompt_ids + gen_ids, level=1)
    diffs = []
    max_gap = 0.0
    off_arg = 0
    for k, (tid, dlp) in enumerate(zip(gen_ids, dec_lps)):
        entry = pl[len(prompt_ids) + k]
        info = entry[str(tid)]
        plp = float(info["logprob"])
        top_lp = max(float(v["logprob"]) for v in entry.values())
        diffs.append(abs(dlp - plp))
        if int(info["rank"]) != 1:
            off_arg += 1
            max_gap = max(max_gap, max(0.0, top_lp - plp))

    mean_dlp = sum(diffs) / max(1, len(diffs))
    needle_ok = code in text
    tf_ok = (mean_dlp <= 0.045) and (max_gap <= 2.0)
    passed = bool(needle_ok and tf_ok and len(gen_ids) > 0)
    return {
        "prompt_tokens": len(prompt_ids),
        "gen_tokens": len(gen_ids),
        "seconds": round(dt, 2),
        "needle_ok": needle_ok,
        "mean_abs_dlp": round(mean_dlp, 6),
        "off_argmax": off_arg,
        "max_gap": round(max_gap, 4),
        "sample_text": text[:100],
        "passed": passed,
    }


def run_nonpow2_sweep(base_url: str, model: str, seed_ids: list[int], run_tag: str,
                      lengths: list[int], concurrencies: list[int], max_tokens: int,
                      max_seq_len: int) -> dict[str, Any]:
    rows = []
    all_ok = True
    ran_cases = 0
    for L in lengths:
        if L + max_tokens + 16 > max_seq_len:
            rows.append({"L": L, "skipped": True, "reason": f"exceeds max_seq_len={max_seq_len}"})
            continue
        for C in concurrencies:
            ran_cases += 1
            prompts = [
                build_exact_token_prompt(base_url, L, seed_ids, f"NP2-{run_tag}-L{L}-C{C}-S{s}")
                for s in range(C)
            ]
            t0 = time.perf_counter()
            outs = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex:
                futs = [ex.submit(stream_one, base_url, model, p, max_tokens) for p in prompts]
                for fut in concurrent.futures.as_completed(futs):
                    outs.append(fut.result())
            wall_s = time.perf_counter() - t0
            ttfts = [o["ttft_ms"] for o in outs]
            all_itl = [x for o in outs for x in o["itls_ms"]]
            total_gen = sum(o["chunks"] for o in outs)
            ok = len(outs) == C and all(o["chunks"] > 0 for o in outs)
            all_ok = all_ok and ok
            itls_sorted = sorted(all_itl) if all_itl else [0.0]
            p99 = itls_sorted[min(len(itls_sorted) - 1, int(0.99 * len(itls_sorted)))]
            row = {
                "L": L,
                "C": C,
                "ttft_p50_ms": round(statistics.median(ttfts), 1),
                "ttft_max_ms": round(max(ttfts), 1),
                "agg_decode_tps": round(total_gen / max(1e-6, wall_s), 1),
                "itl_p50_ms": round(statistics.median(itls_sorted), 1),
                "itl_p99_ms": round(p99, 1),
                "ok": ok,
            }
            rows.append(row)
            print(
                f"  [nonpow2 L={L:5d} C={C}] TTFT_p50={row['ttft_p50_ms']:7.1f}ms "
                f"agg_tps={row['agg_decode_tps']:6.1f} ITL_p50={row['itl_p50_ms']:5.1f}ms "
                f"p99={row['itl_p99_ms']:5.1f}ms -> {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
    return {"rows": rows, "ran_cases": ran_cases, "passed": bool(all_ok and ran_cases > 0)}


def audit_server_log(log_path: str, offset_bytes: int, max_code_pool_mb: float,
                     max_builds_per_b: int, max_evictions: int = 0) -> dict[str, Any]:
    if not log_path:
        return {"skipped": True, "passed": True, "reason": "no --server-log supplied"}
    p = pathlib.Path(log_path)
    if not p.is_file():
        return {"skipped": False, "passed": False, "reason": f"log not found: {log_path}"}
    raw = p.read_bytes()[offset_bytes:].decode("utf-8", errors="replace")
    full_raw = p.read_bytes().decode("utf-8", errors="replace")
    cp_pat = re.compile(
        r"(?:code_pool=|\[CODE_POOL\][^\n]*?\btotal=)([0-9]+(?:\.[0-9]+)?)\s*MiB"
    )
    cp_vals = [float(m.group(1)) for m in cp_pat.finditer(full_raw)]
    cp_win_vals = [float(m.group(1)) for m in cp_pat.finditer(raw)]
    max_cp = max(cp_vals) if cp_vals else 0.0
    max_cp_win = max(cp_win_vals) if cp_win_vals else 0.0

    # Track B_local builds & code_pool evictions triggered during the R4 window
    b_builds: dict[str, int] = {}
    for m in re.finditer(r"B_local=(\d+)\s", raw):
        b = m.group(1)
        b_builds[b] = b_builds.get(b, 0) + 1
    evicts = len(
        re.findall(
            r"\[CODE_POOL\]\s+evict\b|code_pool[^\n]*(?:evict|clear)|evict[^\n]*code_pool|code pool evict",
            raw,
            flags=re.I,
        )
    )
    cp_ok = (len(cp_vals) > 0) and (max_cp <= max_code_pool_mb)
    rebuild_ok = all(cnt <= max_builds_per_b for cnt in b_builds.values())
    evict_ok = (evicts <= max_evictions)
    passed = cp_ok and rebuild_ok and evict_ok
    return {
        "skipped": False,
        "max_code_pool_mb": round(max_cp, 2),
        "max_code_pool_in_window_mb": round(max_cp_win, 2),
        "max_code_pool_limit_mb": max_code_pool_mb,
        "b_local_builds_in_window": b_builds,
        "evictions_in_window": evicts,
        "max_evictions": max_evictions,
        "max_builds_per_b": max_builds_per_b,
        "passed": passed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="R4 Mixed Workload Regression Gate")
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--oracle", default="/dev/shm/g2m/oracle_ppl_bf16_v41.json")
    ap.add_argument("--lengths", default="2057,4105,8201,32777")
    ap.add_argument("--concurrencies", default="1,2,4")
    ap.add_argument("--sweep-max-tokens", type=int, default=48)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--max-code-pool-mb", type=float, default=108.0)
    ap.add_argument("--max-builds-per-b", type=int, default=2,
                    help="Max allowed B_local=X log events during R4 (1st cold shape + <=1)")
    ap.add_argument("--max-evictions", type=int, default=0,
                    help="Max allowed code_pool eviction events during R4 window (default: 0)")
    ap.add_argument("--skip-p5", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    concurrencies = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    if not lengths or any(L <= 0 for L in lengths):
        raise SystemExit(f"FATAL: invalid --lengths {args.lengths!r} (must provide >=1 positive integer)")
    if not concurrencies or any(C <= 0 for C in concurrencies):
        raise SystemExit(f"FATAL: invalid --concurrencies {args.concurrencies!r} (must provide >=1 positive integer)")

    run_tag = args.tag or str(int(time.time()))[-6:]
    health0 = http_get_json(args.url, "/health")
    model = ep.get_model_name(args.url)
    max_seq_len = int(health0.get("max_seq_len", 32768))
    with open(args.oracle, "r", encoding="utf-8") as f:
        seed_ids = [int(x) for x in json.load(f)["ids"]]

    log_offset = 0
    if args.server_log and pathlib.Path(args.server_log).is_file():
        log_offset = pathlib.Path(args.server_log).stat().st_size

    print(f"[R4 1/4] Cold L=8201 interior SWA 0->3 check...", flush=True)
    cold_res = run_cold_8201_swa(args.url, model, seed_ids, run_tag)
    print(
        f"  [cold L=8201] needle_ok={cold_res['needle_ok']} mean|dlp|={cold_res['mean_abs_dlp']:.6f} "
        f"max_gap={cold_res['max_gap']:.4f} -> {'PASS' if cold_res['passed'] else 'FAIL'}",
        flush=True,
    )

    print(f"[R4 2/4] Non-pow2 +9 2D sweep ({lengths} x C={concurrencies})...", flush=True)
    sweep_res = run_nonpow2_sweep(
        args.url, model, seed_ids, run_tag, lengths, concurrencies, args.sweep_max_tokens, max_seq_len
    )

    # Extra B=1 -> 2 -> 4 -> 2 -> 1 transitions specifically to verify steady-state rebuild_count == 0
    print(f"[R4 3/4] Explicit B=1<->2<->4 oscillation check + log audit...", flush=True)
    osc_ok = True
    for c in [1, 2, 4, 2, 1]:
        p = [build_exact_token_prompt(args.url, 2057, seed_ids, f"OSC-{run_tag}-C{c}-S{s}") for s in range(c)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            outs = [fut.result() for fut in [ex.submit(stream_one, args.url, model, x, 24) for x in p]]
        osc_ok = osc_ok and all(o["chunks"] > 0 for o in outs)
    log_res = audit_server_log(
        args.server_log, log_offset, args.max_code_pool_mb, args.max_builds_per_b, args.max_evictions
    )
    print(f"  [log_audit] {log_res}", flush=True)

    p5_res: dict[str, Any] = {"skipped": False, "passed": True}
    cache_mb = int(health0.get("prefix_cache_mb", 0))
    if args.skip_p5 or cache_mb == 0:
        reason = "--skip-p5" if args.skip_p5 else "prefix_cache_mb==0 on server"
        p5_res = {"skipped": True, "passed": True, "reason": reason}
        print(f"[R4 4/4] P5 serving skipped ({reason})", flush=True)
    else:
        print(f"[R4 4/4] Running eval_p5_serving.py (rag,multiturn,interleave)...", flush=True)
        p5_script = pathlib.Path(__file__).resolve().parent / "eval_p5_serving.py"
        p5_out = f"/tmp/r4_p5_{run_tag}.json"
        rc = subprocess.call(
            [sys.executable, str(p5_script), "--url-a", args.url, "--modes", "rag,multiturn,interleave",
             "--tag", f"R4{run_tag}", "--out", p5_out]
        )
        p5_res = {"skipped": False, "passed": (rc == 0), "out": p5_out}

    all_pass = bool(cold_res["passed"] and sweep_res["passed"] and osc_ok and log_res["passed"] and p5_res["passed"])
    report = {
        "url": args.url,
        "run_tag": run_tag,
        "cold_8201": cold_res,
        "nonpow2_sweep": sweep_res,
        "oscillation_ok": osc_ok,
        "log_audit": log_res,
        "p5_serving": p5_res,
        "passed": all_pass,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"eval_r4_mixed: {'ALL PASS' if all_pass else 'FAILED'}", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
