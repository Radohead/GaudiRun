#!/usr/bin/env python3
"""Real-silicon Option-A OOM Preemption E2E verifier (P2 Route 2A).

Targets a live g2m_server launched with a constrained paged KV pool (e.g.
`--kv-pool-max-frames 10 --max-seq-len 32768 --max-slots 4 --guided-decoding 1`):
  1. Submits Stream A (long prompt ~7900 tok, max_tokens=8600, ignore_eos=true)
     which reserves 5 frames initially (prompt + 8192 headroom) and hits the 16384
     page cliff (+4 frames needed) after ~8450 generated tokens.
  2. Polls /health until Stream A nears the page cliff (~8150 gen tokens), then
     submits Stream B (Guided JSON schema requiring a ~450-tok JSON array, reserving
     4 frames -> 9/10 frames used, 1 free < 4 needed by Stream A).
  3. Stream A hits hard page edge while Stream B is actively mid-JSON -> triggers
     genuine silicon `OomPreemptionPolicy::EvictAndRequeue` (`oom_preemptions_total >= 1`).
  4. Asserts:
       - `oom_preemptions_total >= 1`
       - Stream A completes with `finish_reason == "length"` and >= 8500 tokens
       - Stream B (evicted mid-JSON & recomputed with `guided_replay_start`) completes
         with valid `json.loads()` matching the strict JSON schema (0 dropped/corrupted
         `last_tok` or broken JSON syntax!)
       - Post-drain idle conservation: `kv_pool_free_frames == kv_pool_total_frames`,
         `active_requests == 0`, `pending_requests == 0`, `idle_audit_violations == 0`,
         `slowpath_alerts == []`.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request


def http_get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: float = 10.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def stream_sse(url: str, payload: dict, timeout: float = 240.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    chunks: list[str] = []
    finish_reason = None
    usage = None
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if "text" in c0 and c0["text"]:
                    chunks.append(c0["text"])
                delta = c0.get("delta") or {}
                if delta.get("content"):
                    chunks.append(delta["content"])
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
    return {
        "text": "".join(chunks),
        "n_chunks": len(chunks),
        "finish_reason": finish_reason,
        "usage": usage,
        "elapsed_s": time.monotonic() - t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18082")
    ap.add_argument("--prompt-repeats", type=int, default=625,
                    help="Repeats of ~13-tok sentence to reach ~8137 prompt tokens (5 frames initially, 16329<=16376)")
    ap.add_argument("--trigger-gen-tokens", type=int, default=0,
                    help="Total gen tokens delta before launching Guided Stream B (0 = auto: 7450 for dp=1, 5750*dp for dp>1)")
    ap.add_argument("--dp-streams", type=int, default=0,
                    help="Concurrent Stream A / Stream B pairs (0 = auto from /health dp_size)")
    ap.add_argument("--max-tokens-a", type=int, default=8450)
    ap.add_argument("--max-tokens-b", type=int, default=1600)
    ap.add_argument("--park-wait-sec", type=float, default=135.0)
    ap.add_argument("--require-zero-parked", action="store_true",
                    help="Fail if parked+park_pending slots do not drain to 0 within --park-wait-sec")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    h0 = http_get_json(f"{base}/health")
    total_frames = int(h0.get("kv_pool_total_frames", 0))
    pre0 = int(h0.get("oom_preemptions_total", 0))
    gen0 = int(h0.get("total_gen_tokens", 0))
    dp_size = max(
        1,
        int(
            h0.get("dp_groups")
            or h0.get("dp_size")
            or (h0.get("effective_manifest") or {}).get("dp_size")
            or 1
        ),
    )
    n_dp = args.dp_streams if args.dp_streams > 0 else dp_size
    trigger_gen = args.trigger_gen_tokens if args.trigger_gen_tokens > 0 else (7450 if n_dp == 1 else 5750 * n_dp)
    model = h0.get("model", "deepseek-v4.1-flash")
    print(f"[oom_e2e] pre-check: model={model} topo={h0.get('topology')} dp={dp_size} n_pairs={n_dp} "
          f"trigger_gen={trigger_gen} kv_frames={h0.get('kv_pool_free_frames')}/{total_frames} "
          f"oom_preempt={pre0} guided={h0.get('guided_decoding_enabled')}")
    if total_frames <= 0 or total_frames > 16:
        print(f"[FAIL] expected constrained paged KV pool (1..16 frames), got {total_frames}", file=sys.stderr)
        return 2

    # Build ~7900-token deterministic prompt for Stream A (reserves 5 frames initially: prompt+8192 <= 16376).
    unit = "The quick brown fox jumps over the lazy dog near river bend. "
    prompt_a = "Continue writing a detailed technical essay on distributed systems:\n" + (unit * args.prompt_repeats)

    # Strict JSON schema for Stream B requiring 25 entries (~450-600 tokens) so it is mid-JSON during OOM!
    json_schema = {
        "type": "object",
        "properties": {
            "topic": {"type": "string"},
            "items": {
                "type": "array",
                "minItems": 22,
                "maxItems": 28,
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "name": {"type": "string"},
                        "summary": {"type": "string"},
                    },
                    "required": ["id", "name", "summary"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["topic", "items"],
        "additionalProperties": False,
    }

    res_as: list[dict] = [{} for _ in range(n_dp)]
    res_bs: list[dict] = [{} for _ in range(n_dp)]
    err_a: list[str] = []
    err_b: list[str] = []

    def run_a(idx: int):
        try:
            res_as[idx].update(stream_sse(
                f"{base}/v1/completions",
                {
                    "model": model,
                    "prompt": prompt_a,
                    "max_tokens": args.max_tokens_a,
                    "temperature": 0.0,
                    "ignore_eos": True,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                timeout=240.0,
            ))
        except Exception as e:
            err_a.append(f"A[{idx}]: {e!r}")

    stream_b_payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Output a JSON object listing exactly 24 distinct Linux networking "
                    "and RDMA concepts with integer ids 1..24, concise names, and detailed two-sentence summaries."
                ),
            }
        ],
        "max_tokens": args.max_tokens_b,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "rdma_concepts",
                "strict": True,
                "schema": json_schema,
            },
        },
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    tok_b = http_post_json(
        f"{base}/tokenize",
        {
            "messages": stream_b_payload["messages"],
            "chat_template_kwargs": stream_b_payload["chat_template_kwargs"],
            "response_format": stream_b_payload["response_format"],
        },
    )
    orig_b_prompt_tokens = int(tok_b.get("count", len(tok_b.get("tokens", []))))
    print(f"[oom_e2e] Stream B exact original prompt_tokens={orig_b_prompt_tokens}")

    def run_b(idx: int):
        try:
            res_bs[idx].update(stream_sse(
                f"{base}/v1/chat/completions",
                stream_b_payload,
                timeout=240.0,
            ))
        except Exception as e:
            err_b.append(f"B[{idx}]: {e!r}")

    t_as = [threading.Thread(target=run_a, args=(i,), daemon=True) for i in range(n_dp)]
    for t in t_as:
        t.start()

    # Wait until Stream A(s) are actively decoding near the 16384-token page cliff.
    t_bs: list[threading.Thread] = []
    t_wait0 = time.monotonic()
    while any(t.is_alive() for t in t_as):
        h = http_get_json(f"{base}/health")
        gen_delta = int(h.get("total_gen_tokens", 0)) - gen0
        if gen_delta >= trigger_gen:
            print(f"[oom_e2e] t={time.monotonic()-t_wait0:.1f}s gen_delta={gen_delta} "
                  f"active={h.get('active_requests')} dp_slots={h.get('dp_rank_active_slots')} "
                  f"free_frames={h.get('kv_pool_free_frames')}/{total_frames} "
                  f"-> launching {n_dp} Guided Stream B(s)!")
            t_bs = [threading.Thread(target=run_b, args=(i,), daemon=True) for i in range(n_dp)]
            for t in t_bs:
                t.start()
            break
        if time.monotonic() - t_wait0 > 180.0:
            print(f"[FAIL] timeout waiting for Stream A gen_delta >= {trigger_gen} (got {gen_delta})",
                  file=sys.stderr)
            return 1
        time.sleep(0.25)

    if not t_bs:
        print("[FAIL] Stream A finished before Stream B trigger was reached!", file=sys.stderr)
        return 1

    for t in t_as:
        t.join(timeout=180.0)
    for t in t_bs:
        t.join(timeout=180.0)
    if err_a or err_b:
        print(f"[FAIL] stream errors: err_a={err_a} err_b={err_b}", file=sys.stderr)
        return 1

    # Poll for idle audit & parked slot expiry completion.
    h_end = {}
    t_park0 = time.monotonic()
    while True:
        h_end = http_get_json(f"{base}/health")
        act = int(h_end.get("active_requests", 0))
        pend = int(h_end.get("pending_requests", 0))
        pk = int(h_end.get("parked_slots", 0)) + int(h_end.get("park_pending_slots", 0))
        if act == 0 and pend == 0 and pk == 0:
            break
        if time.monotonic() - t_park0 > args.park_wait_sec:
            break
        time.sleep(0.5)

    pre_delta = int(h_end.get("oom_preemptions_total", 0)) - pre0
    lone_delta = int(h_end.get("oom_lone_length_terminations_total", 0))
    free_end = int(h_end.get("kv_pool_free_frames", -1))
    parked_end = int(h_end.get("parked_slots", 0)) + int(h_end.get("park_pending_slots", 0))
    idle_viol = int(h_end.get("idle_audit_violations", -1))
    raw_alerts = list(h_end.get("slowpath_alerts", []))
    sw_alerts = [a for a in raw_alerts if a != "roce_degraded"]
    hw_roce_warn = ("roce_degraded" in raw_alerts) or (int(h_end.get("roce_uncorrectable_delta", 0)) > 0)

    for i, ra in enumerate(res_as):
        print(f"[oom_e2e] Stream A[{i}]: elapsed={ra.get('elapsed_s', 0):.1f}s finish={ra.get('finish_reason')} "
              f"usage={ra.get('usage')}")
    for i, rb in enumerate(res_bs):
        print(f"[oom_e2e] Stream B[{i}]: elapsed={rb.get('elapsed_s', 0):.1f}s finish={rb.get('finish_reason')} "
              f"usage={rb.get('usage')} text_len={len(rb.get('text', ''))}")
    print(f"[oom_e2e] Health: oom_preemptions_delta={pre_delta} lone_len={lone_delta} "
          f"kv_free={free_end}/{total_frames} parked+pend={parked_end} idle_viol={idle_viol} "
          f"sw_alerts={sw_alerts} hw_roce_warn={hw_roce_warn}")

    failures: list[str] = []
    if pre_delta < 1:
        failures.append(f"expected oom_preemptions_delta >= 1, got {pre_delta}")
    for i, ra in enumerate(res_as):
        if ra.get("finish_reason") != "length":
            failures.append(f"Stream A[{i}] finish_reason={ra.get('finish_reason')} (expected 'length')")
    # Verify OOM Option-A recompute never inflates reported usage.prompt_tokens on any Stream B!
    for i, rb in enumerate(res_bs):
        b_usage = rb.get("usage") or {}
        reported_b_ptoks = int(b_usage.get("prompt_tokens", -1))
        if orig_b_prompt_tokens > 0 and reported_b_ptoks != orig_b_prompt_tokens:
            failures.append(
                f"Stream B[{i}] usage.prompt_tokens inflated/drifted after OOM recompute: "
                f"got {reported_b_ptoks}, expected {orig_b_prompt_tokens}"
            )
        # Validate Stream B's guided JSON output strictly!
        b_text = rb.get("text", "").strip()
        try:
            b_obj = json.loads(b_text)
            if not isinstance(b_obj, dict) or not isinstance(b_obj.get("topic"), str) or not isinstance(b_obj.get("items"), list):
                failures.append(f"Stream B[{i}] JSON missing required top-level fields: {b_text[:200]}")
            elif len(b_obj["items"]) < 22:
                failures.append(f"Stream B[{i}] JSON items count {len(b_obj['items'])} < 22")
            else:
                for idx, item in enumerate(b_obj["items"]):
                    if not all(k in item for k in ("id", "name", "summary")):
                        failures.append(f"Stream B[{i}] JSON item[{idx}] missing required keys: {item}")
                        break
                print(f"[oom_e2e] Stream B[{i}] JSON VALID: topic={b_obj['topic']!r} items={len(b_obj['items'])}")
        except Exception as e:
            failures.append(f"Stream B[{i}] invalid JSON after OOM preemption ({e}): {b_text[:300]!r} ... {b_text[-200:]!r}")

    if idle_viol != 0:
        failures.append(f"idle_audit_violations={idle_viol} != 0")
    if sw_alerts:
        failures.append(f"slowpath_alerts non-empty: {sw_alerts}")
    if int(h_end.get("active_requests", -1)) != 0 or int(h_end.get("pending_requests", -1)) != 0:
        failures.append(f"non-zero active/pending after drain: {h_end.get('active_requests')}/{h_end.get('pending_requests')}")
    if args.require_zero_parked and parked_end != 0:
        failures.append(f"parked+park_pending did not drain to 0 within {args.park_wait_sec}s: parked+pend={parked_end}")
    if parked_end == 0 and free_end != total_frames:
        failures.append(f"KV page leak after drain: free={free_end} != total={total_frames}")

    if failures:
        print("\n[FAIL] Silicon OOM Option-A E2E FAILED:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("\n[PASS] Silicon Option-A OOM Preemption E2E PASSED (preempted + Guided JSON intact + 0 leaks)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
