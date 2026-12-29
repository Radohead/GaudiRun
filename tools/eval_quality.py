#!/usr/bin/env python3
"""Comprehensive model inference quality suite for g2m_server (DeepSeek-V4.1-Flash on Gaudi2).

Combines evaluation patterns from:
  - 1Cat-vLLM-Gaudi: Smoke-8, long Chinese essay anti-repetition/gibberish/natural-EOS,
    concurrent B2/multi-stream isolation, mid-stream SSE cancel & recovery, ASCII-safe SSE.
  - robustness: OpenAI protocol validation, robustness (400 on bad params/oversized prompt),
    deterministic seed reproducibility, long-context needle recall.
  - OpenAI HumanEval (164 Python problems): pass@1 at greedy (T=0.0) & sampled (T=0.6, top_p=0.95)
    with isolated per-problem subprocess execution, plus raw /v1/completions + stop sequences.
  - DeepSeek-V4.1 official thinking mode (enable_thinking + reasoning_effort) & multi-turn chat.

Zero external Python dependencies (pure Python 3 stdlib).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import http.client
import json
import math
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


# ---------------------------------------------------------------------------
# HTTP / SSE Client Helpers (pure stdlib)
# ---------------------------------------------------------------------------

def http_json(base_url: str, path: str, payload: dict[str, Any] | None = None,
              timeout: float = 180.0, method: str | None = None) -> tuple[int, dict[str, Any] | str, float]:
    url = base_url.rstrip("/") + path
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method=method or ("POST" if payload is not None else "GET"))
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


def http_raw_post(base_url: str, path: str, raw_body: bytes, timeout: float = 30.0) -> tuple[int, str]:
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(url, data=raw_body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def chat_request(base_url: str, model: str, messages: list[dict[str, Any]],
                 max_tokens: int = 256, temperature: float = 0.0, top_p: float = 1.0,
                 extra: dict[str, Any] | None = None, timeout: float = 240.0) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if extra:
        body.update(extra)
    status, data, dt = http_json(base_url, "/v1/chat/completions", body, timeout=timeout)
    if status != 200 or not isinstance(data, dict):
        return {"ok": False, "status": status, "latency_s": dt, "error": str(data)[:400]}
    ch = data["choices"][0]
    msg = ch.get("message", {})
    usage = data.get("usage", {})
    return {
        "ok": True,
        "status": status,
        "latency_s": round(dt, 3),
        "text": msg.get("content", "") or "",
        "reasoning": msg.get("reasoning_content", "") or "",
        "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


def completion_request(base_url: str, model: str, prompt: str,
                       max_tokens: int = 256, temperature: float = 0.0, top_p: float = 1.0,
                       extra: dict[str, Any] | None = None, timeout: float = 240.0) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if extra:
        body.update(extra)
    status, data, dt = http_json(base_url, "/v1/completions", body, timeout=timeout)
    if status != 200 or not isinstance(data, dict):
        return {"ok": False, "status": status, "latency_s": dt, "error": str(data)[:400]}
    ch = data["choices"][0]
    usage = data.get("usage", {})
    return {
        "ok": True,
        "status": status,
        "latency_s": round(dt, 3),
        "text": ch.get("text", "") or "",
        "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


def sse_chat_request(base_url: str, model: str, messages: list[dict[str, Any]],
                     max_tokens: int = 512, temperature: float = 0.0, top_p: float = 1.0,
                     extra: dict[str, Any] | None = None, cancel_after_lines: int | None = None,
                     timeout: float = 180.0) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
    }
    if extra:
        body.update(extra)
    raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    ttft_s: float | None = None
    data_lines = 0
    bad_json_lines = 0
    bad_line_sep = False
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    saw_done = False

    try:
        conn.request("POST", "/v1/chat/completions", body=raw_body,
                     headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            err = resp.read().decode("utf-8", errors="replace")
            conn.close()
            return {"ok": False, "status": status, "error": err[:400]}

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace")
            if "\u2028" in line or "\u2029" in line:
                bad_line_sep = True
            line_s = line.strip()
            if not line_s or not line_s.startswith("data:"):
                continue
            payload_str = line_s[5:].strip()
            if payload_str == "[DONE]":
                saw_done = True
                break
            data_lines += 1
            if ttft_s is None:
                ttft_s = time.perf_counter() - t0
            try:
                obj = json.loads(payload_str)
                ch = obj["choices"][0]
                delta = ch.get("delta", {})
                if "content" in delta and delta["content"]:
                    content_parts.append(delta["content"])
                if "reasoning_content" in delta and delta["reasoning_content"]:
                    reasoning_parts.append(delta["reasoning_content"])
                if ch.get("finish_reason") is not None:
                    finish_reason = ch["finish_reason"]
            except Exception:
                bad_json_lines += 1

            if cancel_after_lines is not None and data_lines >= cancel_after_lines:
                # Hard close socket mid-stream to simulate real client disconnect
                try:
                    if conn.sock:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                conn.close()
                return {
                    "ok": True,
                    "status": status,
                    "cancelled": True,
                    "data_lines": data_lines,
                    "bad_json_lines": bad_json_lines,
                    "bad_line_sep": bad_line_sep,
                    "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
                    "text": "".join(content_parts),
                    "reasoning": "".join(reasoning_parts),
                }
        conn.close()
        return {
            "ok": bad_json_lines == 0 and not bad_line_sep and saw_done,
            "status": status,
            "cancelled": False,
            "data_lines": data_lines,
            "bad_json_lines": bad_json_lines,
            "bad_line_sep": bad_line_sep,
            "saw_done": saw_done,
            "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
            "wall_s": round(time.perf_counter() - t0, 3),
            "finish_reason": finish_reason,
            "text": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
        }
    except Exception as e:
        try:
            conn.close()
        except Exception:
            pass
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# Anti-Repetition / Gibberish ("车轱辘话") Analyzer
# ---------------------------------------------------------------------------

def analyze_repetition(text: str) -> dict[str, Any]:
    """Detects character/phrase loops, duplicate paragraphs, non-adjacent n-gram
    '车轱辘话' cycling, tail loops, and U+FFFD UTF-8 corruption."""
    has_replacement = "\ufffd" in text

    # 1. Duplicate non-trivial paragraphs (>= 25 chars)
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n+", text) if len(p.strip()) >= 25]
    para_counts = collections.Counter(paras)
    dup_paras = sum(c - 1 for c in para_counts.values() if c > 1)

    # 2. Single-character consecutive run >= 8 (ignoring markdown dividers like --- / === / *** / spaces)
    repeat_char = False
    for m in re.finditer(r"([^\s\-=\*#`~_])\1{7,}", text):
        repeat_char = True
        break

    # 3. Consecutive repeated phrase (>= 12 chars repeated >= 3 times back-to-back)
    compact = re.sub(r"\s+", " ", text)
    repeat_phrase_match = re.search(r"(.{12,120}?)\1{2,}", compact)
    repeat_phrase = repeat_phrase_match is not None

    # 4. Sliding 20-char n-gram frequency (catches non-adjacent '车轱辘话' restatement loops)
    dense = re.sub(r"\s+", "", text)
    max_20gram_count = 0
    worst_20gram = ""
    if len(dense) >= 40:
        counts: collections.Counter[str] = collections.Counter()
        for i in range(0, len(dense) - 19):
            g = dense[i : i + 20]
            counts[g] += 1
        if counts:
            worst_20gram, max_20gram_count = counts.most_common(1)[0]

    # 5. Tail loop check: does the last 360 dense chars end with a >=18-char block repeating >=2x?
    tail = dense[-360:]
    tail_loop = bool(re.search(r"(.{18,140}?)\1{1,}", tail[-280:])) and (
        bool(re.search(r"(.{18,140}?)\1{2,}", tail)) or max_20gram_count >= 4
    )

    # 6. Distinct 4-gram ratio (diversity health metric)
    distinct_4gram_ratio = 1.0
    if len(dense) >= 20:
        grams = [dense[i : i + 4] for i in range(len(dense) - 3)]
        distinct_4gram_ratio = len(set(grams)) / len(grams)

    # Pass criterion: no gibberish, no dup paragraphs, no consecutive char/phrase loops,
    # no severe non-adjacent 20-char n-gram repetition (>= 5x), no tail loop, healthy diversity
    ngram_loop = max_20gram_count >= 5
    low_diversity = (len(dense) >= 300 and distinct_4gram_ratio < 0.55)
    clean = (
        not has_replacement
        and dup_paras == 0
        and not repeat_char
        and not repeat_phrase
        and not ngram_loop
        and not tail_loop
        and not low_diversity
    )
    return {
        "clean": clean,
        "chars": len(text),
        "replacement_char": has_replacement,
        "duplicate_paragraphs": dup_paras,
        "repeat_char": repeat_char,
        "repeat_phrase": repeat_phrase,
        "max_20gram_count": max_20gram_count,
        "worst_20gram": worst_20gram if max_20gram_count >= 3 else "",
        "tail_loop": tail_loop,
        "distinct_4gram_ratio": round(distinct_4gram_ratio, 4),
    }


# ---------------------------------------------------------------------------
# Suite 1: 1Cat Smoke-8 + Correctness (T=0.0 and T=0.6)
# ---------------------------------------------------------------------------

SMOKE_8 = [
    ("arith", "What is 27 * 14? Reply with only the number.", lambda t: "378" in t),
    ("capital", "What is the capital of France? Reply with one word.", lambda t: "paris" in t.lower()),
    ("translate", "Translate to Chinese: Good morning, how are you?",
     lambda t: any(w in t for w in ("早", "你好", "您好"))),
    ("primes", "List the first 5 prime numbers greater than 50, comma-separated. Reply with only the numbers.",
     lambda t: all(p in t for p in ("53", "59", "61", "67", "71"))),
    ("photosynthesis", "用两句中文简要解释光合作用。",
     lambda t: len(t.strip()) >= 15 and any(w in t for w in ("光", "植物", "二氧化碳", "氧气"))),
    ("tcpudp", "Give 3 concise differences between TCP and UDP.",
     lambda t: "TCP" in t and "UDP" in t and len(t.strip()) >= 40),
    ("fib", "Write a concise Python function fib(n) returning the n-th Fibonacci number.",
     lambda t: "def fib" in t and "return" in t),
    ("story", "Write a 3-sentence micro-story about a lighthouse.",
     lambda t: "lighthouse" in t.lower() and len(t.strip()) >= 40),
]


def run_suite_smoke(base_url: str, model: str) -> dict[str, Any]:
    results = []
    for temp, top_p in [(0.0, 1.0), (0.6, 0.95)]:
        for name, prompt, check_fn in SMOKE_8:
            r = chat_request(base_url, model, [{"role": "user", "content": prompt}],
                             max_tokens=1024, temperature=temp, top_p=top_p)
            rep = analyze_repetition(r.get("text", "")) if r["ok"] else {"clean": False}
            correct = bool(r["ok"] and check_fn(r["text"]))
            natural_eos = (r.get("finish_reason") == "stop")
            passed = r["ok"] and correct and natural_eos and rep["clean"]
            results.append({
                "case": f"{name}_T{temp}",
                "passed": passed,
                "correct": correct,
                "natural_eos": natural_eos,
                "finish_reason": r.get("finish_reason"),
                "clean": rep["clean"],
                "completion_tokens": r.get("completion_tokens", 0),
                "latency_s": r.get("latency_s", 0.0),
                "preview": (r.get("text", "") or r.get("error", ""))[:120].replace("\n", "\\n"),
            })
    n_pass = sum(1 for x in results if x["passed"])
    return {"passed": n_pass == len(results), "score": f"{n_pass}/{len(results)}", "cases": results}


# ---------------------------------------------------------------------------
# Suite 2: Multi-Temperature Anti-Repetition ("车轱辘话") & Long Generation
# ---------------------------------------------------------------------------

ANTIREP_CASES = [
    (
        "long_zh_sponge_city",
        [{"role": "user", "content": (
            "请用中文写一篇结构清晰、内容详实的短文，介绍城市海绵建设的核心原理、常见工程措施、"
            "主要收益和落地挑战。要求分成四个小节，每节有小标题，总字数约1200到1500字，结尾自然收束，不要重复段落。"
        )}],
        1536,
        lambda t: len(t) >= 700 and ("海绵" in t),
    ),
    (
        "long_zh_kv_cache",
        [{"role": "user", "content": (
            "请系统性地讲解大语言模型推理中的KV Cache优化技术，包括MQA/GQA、MLA（多头潜在注意力）"
            "和PagedAttention的核心原理、显存收益与工程权衡，最后给出简短总结。总字数控制在1000至1500字左右，结尾自然收束。"
        )}],
        2048,
        lambda t: len(t) >= 400 and ("KV" in t or "MLA" in t),
    ),
    (
        "long_en_spec_decode",
        [{"role": "user", "content": (
            "Write a well-structured technical essay (~600 words) explaining how speculative decoding "
            "accelerates LLM inference while preserving the exact target distribution. Cover draft-verify "
            "mechanics, rejection sampling, batching trade-offs, and conclude cleanly."
        )}],
        1536,
        lambda t: len(t) >= 500 and ("speculative" in t.lower()),
    ),
    (
        "multiturn_zh",
        [
            {"role": "system", "content": "你是一位严谨、简洁的中国古代史与计算机双料教授，回答清晰不啰嗦。"},
            {"role": "user", "content": "请用两句话说明活字印刷术的核心创新。"},
            {"role": "assistant", "content": "活字印刷术将整版雕刻改为可独立拆装、重复使用的单字活字，大幅降低了制版成本与纠错难度。它实现了文字排版的模块化与复用，为大规模知识传播奠定了技术基础。"},
            {"role": "user", "content": "如果把它类比成现代软件工程里的概念，你会选哪两个概念？各用两句话说明理由并自然结尾。"},
        ],
        512,
        lambda t: len(t) >= 80,
    ),
    (
        "math_trains",
        [{"role": "user", "content": (
            "Solve step by step concisely: Train A leaves City X at 8:00 AM at 90 km/h toward City Y, "
            "450 km away. Train B leaves City Y at 9:00 AM at 110 km/h toward City X. "
            "At what exact time do they meet, and how far from City X?"
        )}],
        512,
        lambda t: ("10:48" in t) and ("252" in t),
    ),
]


def run_suite_antirep(base_url: str, model: str, temps: list[float], quick: bool = False) -> dict[str, Any]:
    cases_to_run = ANTIREP_CASES[:3] if quick else ANTIREP_CASES
    temp_configs: list[tuple[str, float, float, dict[str, Any]]] = []
    for t in temps:
        top_p = 1.0 if t <= 1e-4 else 0.95
        temp_configs.append((f"T{t}_nopen", t, top_p, {}))
    # Also verify penalty controls work cleanly at T=0.7 without corrupting output
    temp_configs.append(("T0.7_pen", 0.7, 0.95, {"top_k": 40, "repetition_penalty": 1.05, "frequency_penalty": 0.1}))

    results = []
    # Run different (case, temp) jobs concurrently at C4 to keep total wall time fast (~25-45s)
    jobs = []
    for cfg_name, t, tp, extra in temp_configs:
        for cname, msgs, max_tok, check_fn in cases_to_run:
            # For penalty check, run the long Chinese essay + English essay
            if cfg_name == "T0.7_pen" and cname not in ("long_zh_sponge_city", "long_en_spec_decode"):
                continue
            jobs.append((cfg_name, t, tp, extra, cname, msgs, max_tok, check_fn))

    def _run_one(job):
        cfg_name, t, tp, extra, cname, msgs, max_tok, check_fn = job
        r = chat_request(base_url, model, msgs, max_tokens=max_tok, temperature=t, top_p=tp, extra=extra, timeout=240.0)
        if not r["ok"]:
            return {"case": f"{cname}@{cfg_name}", "passed": False, "error": r.get("error", "")}
        rep = analyze_repetition(r["text"])
        natural_eos = (r["finish_reason"] == "stop")
        content_ok = bool(check_fn(r["text"]))
        passed = rep["clean"] and natural_eos and content_ok
        return {
            "case": f"{cname}@{cfg_name}",
            "passed": passed,
            "natural_eos": natural_eos,
            "finish_reason": r["finish_reason"],
            "content_ok": content_ok,
            "completion_tokens": r["completion_tokens"],
            "latency_s": r["latency_s"],
            **rep,
            "tail_preview": r["text"][-120:].replace("\n", "\\n"),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_run_one, jobs))

    n_pass = sum(1 for x in results if x["passed"])
    n_clean = sum(1 for x in results if x.get("clean"))
    n_eos = sum(1 for x in results if x.get("natural_eos"))
    return {
        "passed": n_pass == len(results),
        "score": f"{n_pass}/{len(results)}",
        "clean_no_loop": f"{n_clean}/{len(results)}",
        "natural_eos": f"{n_eos}/{len(results)}",
        "cases": results,
    }


# ---------------------------------------------------------------------------
# Suite 3: OpenAI HumanEval (164 Python problems, pass@1) + /v1/completions stop
# ---------------------------------------------------------------------------

def extract_humaneval_code(prompt: str, entry_point: str, response: str) -> str:
    """Robustly assemble executable Python code from model chat response + HumanEval prompt."""
    text = response.strip()
    # Prefer fenced ```python ... ``` or ``` ... ``` block
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick block defining entry_point if any, else first non-empty block
        chosen = None
        for b in blocks:
            if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", b, flags=re.MULTILINE):
                chosen = b
                break
        code = chosen if chosen is not None else blocks[0]
    else:
        code = text

    # Strip leading markdown residue if any
    code = re.sub(r"^```(?:python|py)?\s*\n?", "", code)
    code = re.sub(r"\n?```\s*$", "", code)

    # Case A: model outputted full function `def entry_point(...):`
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE):
        # Preserve imports and helper functions from `prompt` that appear BEFORE `def entry_point`
        m = re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", prompt, flags=re.MULTILINE)
        prefix = prompt[: m.start()] if m else ""
        return prefix + "\n" + code + "\n"

    # Case B: model outputted only the function body (indented or unindented)
    lines = code.splitlines()
    # Drop empty leading lines
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return prompt + "\n    pass\n"
    first_indent = len(lines[0]) - len(lines[0].lstrip(" \t"))
    if first_indent == 0:
        lines = [("    " + ln if ln.strip() else "") for ln in lines]
    return prompt + "\n" + "\n".join(lines) + "\n"


def execute_humaneval_one(program: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    full_src = f"{program}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_src],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode == 0:
            return True, "pass"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        last_line = err[-1] if err else f"rc={proc.returncode}"
        return False, last_line[:160]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


HUMANEVAL_MAX_TOKENS = 1024
_SYNTAX_ERROR_TAGS = frozenset({"SyntaxError", "IndentationError", "TabError"})


def classify_humaneval_failures(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Partition HumanEval outcomes into reconciled, non-overlapping failure buckets.

    Separates `finish_reason == "length"` truncation (e.g., valid code cut off at
    the token limit) from true syntax/indentation errors on natural stops without
    masking genuine `SyntaxError`/`IndentationError`/`TabError` bugs.
    """
    err_buckets: collections.Counter[str] = collections.Counter()
    failed_ids: list[dict[str, Any]] = []
    length_trunc_all = 0
    failed_len_trunc = 0
    failed_len_trunc_syntax = 0
    failed_len_trunc_other = 0
    true_syntax_errors = 0
    natural_stop_non_syntax_errors = 0
    true_syntax_ids: list[str] = []
    length_trunc_ids: list[str] = []

    for x in rows:
        fin = x.get("finish_reason")
        is_len = (fin == "length")
        if is_len:
            length_trunc_all += 1
        if x.get("passed"):
            continue
        reason_str = x.get("reason") or x.get("error") or "unknown"
        tag = reason_str.split(":")[0].strip()
        is_syn = tag in _SYNTAX_ERROR_TAGS
        err_buckets[tag] += 1
        if is_len:
            failed_len_trunc += 1
            length_trunc_ids.append(x["task_id"])
            if is_syn:
                failed_len_trunc_syntax += 1
                category = "length_truncated_syntax"
            else:
                failed_len_trunc_other += 1
                category = "length_truncated_other"
        elif is_syn:
            true_syntax_errors += 1
            true_syntax_ids.append(x["task_id"])
            category = "true_syntax_error"
        else:
            natural_stop_non_syntax_errors += 1
            category = "non_syntax_error"
        failed_ids.append({
            "task_id": x["task_id"],
            "reason": reason_str,
            "finish_reason": fin,
            "category": category,
        })

    failed_total = len(failed_ids)
    assert failed_len_trunc_syntax + failed_len_trunc_other == failed_len_trunc
    assert failed_len_trunc + true_syntax_errors + natural_stop_non_syntax_errors == failed_total
    return {
        "failed_total": failed_total,
        "length_truncated": length_trunc_all,
        "failed_length_truncated": failed_len_trunc,
        "failed_length_truncated_syntax": failed_len_trunc_syntax,
        "failed_length_truncated_other": failed_len_trunc_other,
        "true_syntax_errors": true_syntax_errors,
        "natural_stop_non_syntax_errors": natural_stop_non_syntax_errors,
        "true_syntax_task_ids": true_syntax_ids,
        "length_truncated_task_ids": length_trunc_ids,
        "error_taxonomy": dict(err_buckets),
        "failed_samples": failed_ids,
    }


def run_humaneval_pass(base_url: str, model: str, problems: list[dict[str, Any]],
                       temperature: float, top_p: float, concurrency: int,
                       dump_failures_path: str = "",
                       max_tokens: int = HUMANEVAL_MAX_TOKENS) -> dict[str, Any]:
    sys_msg = (
        "You are an expert Python programmer. Complete the requested Python function accurately "
        "according to its signature and docstring. Output ONLY a single ```python code block "
        "containing the complete function (including any necessary imports), with no explanation."
    )
    t0 = time.perf_counter()

    def _solve(prob: dict[str, Any]) -> dict[str, Any]:
        tid = prob["task_id"]
        prompt = prob["prompt"]
        ep = prob["entry_point"]
        r = chat_request(
            base_url,
            model,
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{prompt}```"},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            timeout=240.0,
        )
        if not r["ok"]:
            row: dict[str, Any] = {"task_id": tid, "passed": False, "error": f"HTTP:{r.get('error', '')}", "tokens": 0}
            if dump_failures_path:
                # chat_request() returns keys "text"/"reasoning"; absent on HTTP failure -> ""
                row["_diag"] = {
                    "task_id": tid,
                    "passed": False,
                    "reason": f"HTTP:{r.get('error', '')}",
                    "finish_reason": r.get("finish_reason"),
                    "tokens": 0,
                    "clean_no_loop": False,
                    "rep_detail": None,
                    "raw_text": r.get("text", ""),
                    "reasoning_text": r.get("reasoning", ""),
                    "extracted_code": None,
                }
            return row
        code = extract_humaneval_code(prompt, ep, r["text"])
        ok, reason = execute_humaneval_one(code, prob["test"], ep, timeout_s=5.0)
        rep = analyze_repetition(r["text"])
        row = {
            "task_id": tid,
            "passed": ok,
            "reason": reason,
            "finish_reason": r["finish_reason"],
            "tokens": r["completion_tokens"],
            "latency_s": r["latency_s"],
            "clean_no_loop": rep["clean"],
        }
        if dump_failures_path and not ok:
            # Kept off the public row; popped below and routed only to --dump-failures
            raw_text = r.get("text", "")
            reasoning_text = r.get("reasoning", "")
            row["_diag"] = {
                "task_id": tid,
                "passed": False,
                "reason": reason,
                "finish_reason": r["finish_reason"],
                "tokens": r["completion_tokens"],
                "clean_no_loop": rep["clean"],
                "rep_detail": rep,
                "raw_text": raw_text,
                "reasoning_text": reasoning_text,
                "extracted_code": code,
            }
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        rows = list(ex.map(_solve, problems))

    dump_failures: list[dict[str, Any]] = []
    if dump_failures_path:
        for x in rows:
            diag = x.pop("_diag", None)
            if diag is not None:
                dump_failures.append(diag)

    wall_s = time.perf_counter() - t0
    passed = sum(1 for x in rows if x["passed"])
    total = len(rows)
    total_toks = sum(x.get("tokens", 0) for x in rows)
    clean_cnt = sum(1 for x in rows if x.get("clean_no_loop", True))
    fb = classify_humaneval_failures(rows)

    res: dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p,
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "passed": passed,
        "total": total,
        "pass_at_1": round(100.0 * passed / total, 2) if total else 0.0,
        "clean_no_loop": f"{clean_cnt}/{total}",
        "length_truncated": fb["length_truncated"],
        "failed_length_truncated": fb["failed_length_truncated"],
        "failed_length_truncated_syntax": fb["failed_length_truncated_syntax"],
        "failed_length_truncated_other": fb["failed_length_truncated_other"],
        "true_syntax_errors": fb["true_syntax_errors"],
        "natural_stop_non_syntax_errors": fb["natural_stop_non_syntax_errors"],
        "failure_breakdown": {
            "failed_total": fb["failed_total"],
            "length_truncated_total": fb["failed_length_truncated"],
            "length_truncated_syntax": fb["failed_length_truncated_syntax"],
            "length_truncated_other": fb["failed_length_truncated_other"],
            "true_syntax_errors": fb["true_syntax_errors"],
            "natural_stop_non_syntax_errors": fb["natural_stop_non_syntax_errors"],
            "true_syntax_task_ids": fb["true_syntax_task_ids"],
            "length_truncated_task_ids": fb["length_truncated_task_ids"],
        },
        "total_completion_tokens": total_toks,
        "wall_s": round(wall_s, 2),
        "agg_tok_per_s": round(total_toks / wall_s, 1) if wall_s > 0 else 0.0,
        "error_taxonomy": fb["error_taxonomy"],
        "failed_samples": fb["failed_samples"][:20],
    }
    if dump_failures_path:
        # Private key: popped by run_suite_humaneval, never written to --output
        res["_dump_failures"] = dump_failures
    return res


def write_failure_dump(dump_path: str, base_url: str, model: str,
                       runs: list[dict[str, Any]]) -> pathlib.Path:
    """Write full failed-sample diagnostics (raw model output + extracted code) to disk.

    Path ending in `.jsonl` -> one flat JSON object per failed sample;
    otherwise                -> single UTF-8 JSON object {"url", "model", "runs": [...]}.
    """
    out_p = pathlib.Path(dump_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.suffix.lower() == ".jsonl":
        with open(out_p, "w", encoding="utf-8") as f:
            for run in runs:
                for fail in run.get("failures", []):
                    rec: dict[str, Any] = {"url": base_url, "model": model, "temperature": run.get("temperature")}
                    rec.update(fail)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        payload = {"url": base_url, "model": model, "runs": runs}
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_p


def run_suite_humaneval(base_url: str, model: str, dataset_path: pathlib.Path,
                        limit: int, temps: list[float], concurrency: int,
                        dump_failures_path: str = "", task_ids: str = "",
                        max_tokens: int = HUMANEVAL_MAX_TOKENS) -> dict[str, Any]:
    task_id_filter = {t.strip() for t in task_ids.split(",") if t.strip()}
    problems = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            prob = json.loads(line)
            if task_id_filter and prob.get("task_id") not in task_id_filter:
                continue
            problems.append(prob)
            if limit > 0 and len(problems) >= limit:
                break

    if task_id_filter and not problems:
        raise ValueError(f"--humaneval-task-ids matched 0 problems in {dataset_path}: {sorted(task_id_filter)}")

    runs = []
    dump_runs: list[dict[str, Any]] = []
    for t in temps:
        tp = 1.0 if t <= 1e-4 else 0.95
        res = run_humaneval_pass(base_url, model, problems, t, tp, concurrency,
                                 dump_failures_path=dump_failures_path,
                                 max_tokens=max_tokens)
        dump_failures = res.pop("_dump_failures", None)
        if dump_failures is not None:
            dump_runs.append({"temperature": t, "failures": dump_failures})
        runs.append(res)
        print(f"  [HumanEval T={t}] pass@1 = {res['passed']}/{res['total']} ({res['pass_at_1']}%) "
              f"wall={res['wall_s']}s ({res['agg_tok_per_s']} tok/s) max_tok={res['max_tokens']} "
              f"trunc={res['length_truncated']}(fail={res['failed_length_truncated']},len_syn={res['failed_length_truncated_syntax']}) "
              f"true_syntax={res['true_syntax_errors']} other_fail={res['natural_stop_non_syntax_errors']} "
              f"clean={res['clean_no_loop']}", flush=True)

    if dump_failures_path:
        dumped_p = write_failure_dump(dump_failures_path, base_url, model, dump_runs)
        n_dumped = sum(len(run["failures"]) for run in dump_runs)
        print(f"  [HumanEval] Dumped {n_dumped} failed-sample diagnostics -> {dumped_p}", flush=True)

    # Also test raw /v1/completions with stop sequences on first 5 problems
    stop_ok = 0
    stop_cases = []
    for prob in problems[:5]:
        r = completion_request(
            base_url,
            model,
            prob["prompt"],
            max_tokens=384,
            temperature=0.0,
            extra={"stop": ["\nclass ", "\ndef ", "\nif __name__", "\n#", "\nprint("]},
        )
        if r["ok"]:
            code = prob["prompt"] + r["text"] + "\n"
            ok, reason = execute_humaneval_one(code, prob["test"], prob["entry_point"])
            no_stop_leak = not any(s in r["text"] for s in ("\nclass ", "\ndef ", "\nif __name__"))
            if ok and no_stop_leak:
                stop_ok += 1
            stop_cases.append({"task_id": prob["task_id"], "ok": ok, "no_stop_leak": no_stop_leak,
                               "finish_reason": r["finish_reason"], "reason": reason})
        else:
            stop_cases.append({"task_id": prob["task_id"], "ok": False, "error": r.get("error", "")})

    all_good = all(r["pass_at_1"] >= 75.0 for r in runs)
    return {
        "passed": all_good,
        "runs": runs,
        "raw_completions_stop_check": {"passed": f"{stop_ok}/{len(stop_cases)}", "cases": stop_cases},
    }


# ---------------------------------------------------------------------------
# Suite 4: Multi-Stream Concurrent Isolation (C8 + C32)
# ---------------------------------------------------------------------------

def run_suite_concurrency(base_url: str, model: str) -> dict[str, Any]:
    stages = {}
    all_ok = True
    for conc in (8, 32):
        # Construct heterogeneous prompts with unique verifiable arithmetic & secret tags
        def _make_job(i: int):
            a = 13 + i * 3
            b = 7 + (i % 9) * 2
            ans = str(a * b)
            tag = f"TAG_{conc}_{i:02d}"
            temp = 0.0 if (i % 2 == 0) else 0.6
            top_p = 1.0 if temp == 0.0 else 0.95
            if i % 3 == 0:
                prompt = f"计算 {a} * {b} 的精确结果，并原样附上标识 {tag}。只输出一行，不要解释。"
            else:
                prompt = f"Compute {a} * {b} exactly and echo the code {tag} on one short line."
            return i, tag, ans, temp, top_p, prompt

        jobs = [_make_job(i) for i in range(conc)]
        other_tags = {j[1] for j in jobs}
        t0 = time.perf_counter()

        def _exec(job):
            i, tag, ans, temp, top_p, prompt = job
            r = chat_request(base_url, model, [{"role": "user", "content": prompt}],
                             max_tokens=96, temperature=temp, top_p=top_p)
            if not r["ok"]:
                return {"idx": i, "passed": False, "error": r.get("error", "")}
            txt = r["text"]
            has_ans = ans in txt
            has_tag = tag in txt
            bleed = [ot for ot in other_tags if ot != tag and ot in txt]
            natural_eos = (r["finish_reason"] == "stop")
            return {
                "idx": i,
                "passed": has_ans and has_tag and not bleed and natural_eos,
                "has_ans": has_ans,
                "has_tag": has_tag,
                "bleed": bleed,
                "finish_reason": r["finish_reason"],
                "tokens": r["completion_tokens"],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            rows = list(ex.map(_exec, jobs))
        wall_s = round(time.perf_counter() - t0, 2)
        n_pass = sum(1 for x in rows if x["passed"])
        n_bleed = sum(1 for x in rows if x.get("bleed"))
        ok = (n_pass == conc and n_bleed == 0)
        if not ok:
            all_ok = False
        stages[f"C{conc}"] = {
            "passed": ok,
            "score": f"{n_pass}/{conc}",
            "cross_slot_bleed": n_bleed,
            "wall_s": wall_s,
            "failed": [x for x in rows if not x["passed"]][:5],
        }
    return {"passed": all_ok, "stages": stages}


# ---------------------------------------------------------------------------
# Suite 5: 1Cat Streaming Cancel + Recovery + SSE ASCII Safety
# ---------------------------------------------------------------------------

def run_suite_cancel_and_sse(base_url: str, model: str) -> dict[str, Any]:
    # 1. Full normal SSE stream check (including Unicode/Chinese)
    s_ok = sse_chat_request(
        base_url,
        model,
        [{"role": "user", "content": "用三句话简洁介绍人工智能的发展历程。"}],
        max_tokens=256,
        temperature=0.6,
        top_p=0.95,
    )

    # 2. Mid-stream cancel after 20 SSE chunks
    s_cancel = sse_chat_request(
        base_url,
        model,
        [{"role": "user", "content": "Write a detailed 800-word essay about ocean exploration history."}],
        max_tokens=800,
        temperature=0.6,
        top_p=0.95,
        cancel_after_lines=20,
    )
    time.sleep(0.3)

    # 3. Immediate recovery check (1Cat's exact 7 * 9 -> 63 test)
    rec = chat_request(
        base_url,
        model,
        [{"role": "user", "content": "What is 7 * 9? Reply with only the number."}],
        max_tokens=32,
        temperature=0.0,
    )
    h_status, h_data, _ = http_json(base_url, "/health")
    health_clean = (h_status == 200 and isinstance(h_data, dict) and h_data.get("active_requests", -1) == 0)
    passed = (
        s_ok.get("ok", False)
        and s_ok.get("finish_reason") == "stop"
        and s_cancel.get("ok", False)
        and s_cancel.get("cancelled", False)
        and rec.get("ok", False)
        and "63" in rec.get("text", "")
        and rec.get("finish_reason") == "stop"
        and health_clean
    )
    return {
        "passed": passed,
        "normal_sse": {
            "ok": s_ok.get("ok"),
            "data_lines": s_ok.get("data_lines"),
            "finish_reason": s_ok.get("finish_reason"),
            "bad_line_sep": s_ok.get("bad_line_sep"),
            "ttft_s": s_ok.get("ttft_s"),
        },
        "cancel_sse": {
            "ok": s_cancel.get("ok"),
            "cancelled_lines": s_cancel.get("data_lines"),
        },
        "recovery": {
            "ok": rec.get("ok"),
            "text": rec.get("text", "").strip()[:40],
            "finish_reason": rec.get("finish_reason"),
        },
        "health_active_zero": health_clean,
    }


# ---------------------------------------------------------------------------
# Suite 6: OpenAI Protocol Robustness & Deterministic Seed
# ---------------------------------------------------------------------------

def run_suite_robustness(base_url: str, model: str) -> dict[str, Any]:
    checks = []
    # Bad JSON -> 400
    st, _ = http_raw_post(base_url, "/v1/chat/completions", b"{not valid json")
    checks.append(("bad_json_400", st == 400, st))

    bad_payloads = [
        ("empty_messages_400", {"model": model, "messages": []}),
        ("neg_temp_400", {"model": model, "messages": [{"role": "user", "content": "hi"}], "temperature": -0.5}),
        ("zero_top_p_400", {"model": model, "messages": [{"role": "user", "content": "hi"}], "top_p": 0.0}),
        ("gt1_top_p_400", {"model": model, "messages": [{"role": "user", "content": "hi"}], "top_p": 1.5}),
        ("zero_max_tok_400", {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}),
        ("bad_rp_400", {"model": model, "messages": [{"role": "user", "content": "hi"}], "repetition_penalty": 0.0}),
        ("bad_pp_400", {"model": model, "messages": [{"role": "user", "content": "hi"}], "presence_penalty": 3.0}),
    ]
    for name, payload in bad_payloads:
        st, _, _ = http_json(base_url, "/v1/chat/completions", payload, timeout=30.0)
        checks.append((name, st == 400, st))

    # Deterministic seed check at T=0.7, top_p=0.95
    seed_prompt = [{"role": "user", "content": "Give 3 creative names for a fast neural inference engine."}]
    r1 = chat_request(base_url, model, seed_prompt, max_tokens=96, temperature=0.7, top_p=0.95, extra={"seed": 202604})
    r2 = chat_request(base_url, model, seed_prompt, max_tokens=96, temperature=0.7, top_p=0.95, extra={"seed": 202604})
    seed_match = bool(r1["ok"] and r2["ok"] and r1["text"] == r2["text"] and len(r1["text"]) > 10)
    checks.append(("deterministic_seed_T0.7", seed_match, f"len={len(r1.get('text',''))}"))

    # Post-robustness recovery
    rec = chat_request(base_url, model, [{"role": "user", "content": "Reply OK."}], max_tokens=16, temperature=0.0)
    checks.append(("post_robustness_ok", bool(rec["ok"] and len(rec["text"].strip()) > 0), rec.get("status")))

    n_pass = sum(1 for _, ok, _ in checks if ok)
    return {
        "passed": n_pass == len(checks),
        "score": f"{n_pass}/{len(checks)}",
        "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in checks],
    }


# ---------------------------------------------------------------------------
# Suite 7: Long-Context Needle-in-a-Haystack Recall (4K & 16K)
# ---------------------------------------------------------------------------

def run_suite_longctx(base_url: str, model: str, max_seq_len: int) -> dict[str, Any]:
    filler_para = (
        "In distributed systems engineering, careful scheduling of compute kernels and communication "
        "collectives minimizes pipeline bubbles and preserves memory bandwidth utilization across "
        "accelerator topologies. Hardware telemetry logs record queue occupancy, DMA burst lengths, "
        "and cache hit ratios at sub-millisecond intervals for offline capacity planning.\n"
    )  # ~50 tokens per paragraph

    targets = [(4096, 0.35, "ATLAS-QUARTZ-7391")]
    if max_seq_len >= 20000:
        targets.append((16384, 0.65, "ORION-COBALT-4829"))

    cases = []
    for approx_toks, depth, needle_code in targets:
        n_paras = max(20, int(approx_toks / 52))
        insert_at = int(n_paras * depth)
        chunks = []
        for idx in range(n_paras):
            if idx == insert_at:
                chunks.append(f"\n[CRITICAL ARCHIVE ENTRY] The verified vault authorization code is {needle_code}. Remember this exact code.\n")
            chunks.append(f"[Section {idx:04d}] " + filler_para)
        haystack = "".join(chunks)
        prompt = (
            "Read the technical archive below carefully and extract the exact verified vault "
            "authorization code. Reply with ONLY the code.\n\n"
            + haystack
            + "\nQuestion: What is the exact verified vault authorization code? Reply with ONLY the code."
        )
        r = chat_request(base_url, model, [{"role": "user", "content": prompt}],
                         max_tokens=64, temperature=0.0, timeout=300.0)
        ok = bool(r["ok"] and needle_code in r["text"] and r["finish_reason"] == "stop")
        cases.append({
            "target_ctx": approx_toks,
            "depth": depth,
            "prompt_tokens": r.get("prompt_tokens", 0),
            "latency_s": r.get("latency_s", 0.0),
            "passed": ok,
            "finish_reason": r.get("finish_reason"),
            "output": (r.get("text", "") or r.get("error", ""))[:80].replace("\n", "\\n"),
        })
    return {"passed": all(c["passed"] for c in cases), "cases": cases}


# ---------------------------------------------------------------------------
# Suite 8: DeepSeek-V4.1 Official Thinking Mode (enable_thinking + reasoning_effort)
# ---------------------------------------------------------------------------

def run_suite_thinking(base_url: str, model: str) -> dict[str, Any]:
    # Non-stream thinking mode with reasoning_effort="low" (budget=50)
    r_non = chat_request(
        base_url,
        model,
        [{"role": "user", "content": "How many times does the letter 'r' appear in the word 'strawberry'? Give the exact integer."}],
        max_tokens=1024,
        temperature=0.6,
        top_p=0.95,
        extra={"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "low"},
    )
    ok_non = bool(
        r_non["ok"]
        and len(r_non["reasoning"].strip()) >= 20
        and "3" in r_non["text"]
        and "</think>" not in r_non["text"]
        and r_non["finish_reason"] == "stop"
    )

    # SSE streaming thinking mode
    r_sse = sse_chat_request(
        base_url,
        model,
        [{"role": "user", "content": "What is 17 * 23? Think briefly and give the exact integer."}],
        max_tokens=1024,
        temperature=0.6,
        top_p=0.95,
        extra={"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": 40},
    )
    ok_sse = bool(
        r_sse.get("ok")
        and len(r_sse.get("reasoning", "").strip()) >= 10
        and "391" in r_sse.get("text", "")
        and "</think>" not in r_sse.get("text", "")
        and r_sse.get("finish_reason") == "stop"
    )
    return {
        "passed": ok_non and ok_sse,
        "non_stream": {
            "passed": ok_non,
            "reasoning_chars": len(r_non.get("reasoning", "")),
            "content": r_non.get("text", "")[:120].replace("\n", "\\n"),
            "finish_reason": r_non.get("finish_reason"),
        },
        "sse_stream": {
            "passed": ok_sse,
            "reasoning_chars": len(r_sse.get("reasoning", "")),
            "content": r_sse.get("text", "")[:120].replace("\n", "\\n"),
            "finish_reason": r_sse.get("finish_reason"),
        },
    }


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """Offline Prove-RED -> Prove-GREEN self-test for HumanEval failure classification & budget."""
    assert HUMANEVAL_MAX_TOKENS == 1024, f"expected HUMANEVAL_MAX_TOKENS=1024, got {HUMANEVAL_MAX_TOKENS}"

    # 1. Execute real Python snippets to verify exact reason strings produced by execute_humaneval_one()
    ok_pass, r_pass = execute_humaneval_one("def f(x):\n    return x + 1\n", "def check(fn): assert fn(1) == 2", "f")
    assert ok_pass and r_pass == "pass"

    # Simulated HumanEval/32 mid-line truncation (`if abs(fmid) < 1` cut off at max_tokens)
    ok_trunc, r_trunc = execute_humaneval_one(
        "def f(x):\n    if abs(x) < 1\n", "def check(fn): assert fn(0) == 0", "f"
    )
    assert not ok_trunc and r_trunc.startswith("SyntaxError:"), f"unexpected trunc reason: {r_trunc!r}"

    # Genuine syntax error on natural stop
    ok_syn, r_syn = execute_humaneval_one(
        "def f(x):\n    return (x + \n", "def check(fn): assert fn(0) == 0", "f"
    )
    assert not ok_syn and r_syn.startswith("SyntaxError:"), f"unexpected syn reason: {r_syn!r}"

    # Genuine indentation error on natural stop
    ok_ind, r_ind = execute_humaneval_one(
        "def f(x):\nreturn x\n", "def check(fn): assert fn(0) == 0", "f"
    )
    assert not ok_ind and r_ind.startswith("IndentationError:"), f"unexpected indent reason: {r_ind!r}"

    # Logic error (AssertionError)
    ok_assert, r_assert = execute_humaneval_one(
        "def f(x):\n    return x + 2\n", "def check(fn): assert fn(1) == 2", "f"
    )
    assert not ok_assert and r_assert.startswith("AssertionError"), f"unexpected assert reason: {r_assert!r}"

    # 2. Prove-RED case A: Length truncation MUST be isolated from true_syntax_errors
    fb_trunc = classify_humaneval_failures([
        {"task_id": "HumanEval/0", "passed": True, "reason": "pass", "finish_reason": "stop"},
        {"task_id": "HumanEval/32", "passed": False, "reason": r_trunc, "finish_reason": "length"},
    ])
    assert fb_trunc["failed_total"] == 1
    assert fb_trunc["length_truncated"] == 1
    assert fb_trunc["failed_length_truncated"] == 1
    assert fb_trunc["failed_length_truncated_syntax"] == 1
    assert fb_trunc["failed_length_truncated_other"] == 0
    assert fb_trunc["true_syntax_errors"] == 0
    assert fb_trunc["natural_stop_non_syntax_errors"] == 0
    assert fb_trunc["failed_samples"][0]["category"] == "length_truncated_syntax"

    # 3. Prove-RED case B: True SyntaxError & IndentationError on natural stop MUST NEVER be masked
    fb_true = classify_humaneval_failures([
        {"task_id": "HumanEval/10", "passed": False, "reason": r_syn, "finish_reason": "stop"},
        {"task_id": "HumanEval/11", "passed": False, "reason": r_ind, "finish_reason": "stop"},
    ])
    assert fb_true["failed_total"] == 2
    assert fb_true["failed_length_truncated"] == 0
    assert fb_true["true_syntax_errors"] == 2
    assert fb_true["true_syntax_task_ids"] == ["HumanEval/10", "HumanEval/11"]
    assert all(s["category"] == "true_syntax_error" for s in fb_true["failed_samples"])

    # 4. Mixed reconciliation test (passing-on-length + len_syn + len_other + true_syn + true_indent + assert + HTTP)
    fb_mix = classify_humaneval_failures([
        {"task_id": "HumanEval/1", "passed": True, "reason": "pass", "finish_reason": "stop"},
        {"task_id": "HumanEval/2", "passed": True, "reason": "pass", "finish_reason": "length"},
        {"task_id": "HumanEval/32", "passed": False, "reason": r_trunc, "finish_reason": "length"},
        {"task_id": "HumanEval/33", "passed": False, "reason": "TimeoutExpired", "finish_reason": "length"},
        {"task_id": "HumanEval/40", "passed": False, "reason": r_syn, "finish_reason": "stop"},
        {"task_id": "HumanEval/41", "passed": False, "reason": r_ind, "finish_reason": "stop"},
        {"task_id": "HumanEval/50", "passed": False, "reason": r_assert, "finish_reason": "stop"},
        {"task_id": "HumanEval/60", "passed": False, "error": "HTTP:503", "finish_reason": None},
    ])
    assert fb_mix["length_truncated"] == 3  # 1 passed + 2 failed
    assert fb_mix["failed_total"] == 6
    assert fb_mix["failed_length_truncated"] == 2
    assert fb_mix["failed_length_truncated_syntax"] == 1
    assert fb_mix["failed_length_truncated_other"] == 1
    assert fb_mix["true_syntax_errors"] == 2
    assert fb_mix["natural_stop_non_syntax_errors"] == 2
    assert fb_mix["error_taxonomy"]["SyntaxError"] == 2
    assert fb_mix["error_taxonomy"]["IndentationError"] == 1
    assert fb_mix["error_taxonomy"]["AssertionError"] == 1
    assert fb_mix["error_taxonomy"]["TimeoutExpired"] == 1
    assert fb_mix["error_taxonomy"]["HTTP"] == 1
    print("GREEN: eval_quality.py --self-test passed (max_tokens=1024, length_trunc vs true_syntax reconciled 6/6).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Comprehensive quality evaluation for g2m_server")
    ap.add_argument("--self-test", action="store_true",
                    help="Run offline self-test verifying HumanEval max_tokens=1024 and failure taxonomy split")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="")
    ap.add_argument("--humaneval", default="./eval_data/HumanEval.jsonl")
    ap.add_argument("--humaneval-limit", type=int, default=164)
    ap.add_argument("--humaneval-concurrency", type=int, default=16)
    ap.add_argument("--humaneval-temps", default="0.0,0.6")
    ap.add_argument("--humaneval-max-tokens", type=int, default=HUMANEVAL_MAX_TOKENS,
                    help="Max completion tokens per HumanEval problem (default 1024)")
    ap.add_argument("--humaneval-task-ids", default="",
                    help="Optional comma-separated HumanEval task_id filter (e.g. 'HumanEval/32'); default '' = all tasks")
    ap.add_argument("--dump-failures", default="",
                    help="Optional path (.json or .jsonl) to dump full raw model output + extracted code for failed HumanEval samples")
    ap.add_argument("--antirep-temps", default="0.0,0.6,0.7,1.0")
    ap.add_argument("--suites", default="smoke,antirep,humaneval,concurrency,cancel,robustness,longctx,thinking")
    ap.add_argument("--quick", action="store_true", help="Fast mode (subset for quick sanity/parity)")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    valid_suites = {"smoke", "antirep", "humaneval", "concurrency", "cancel", "robustness", "longctx", "thinking"}
    unknown_suites = [s for s in suites if s not in valid_suites]
    if not suites or unknown_suites:
        raise SystemExit(f"FATAL: invalid --suites (got={suites}, unknown={unknown_suites}, valid={sorted(valid_suites)})")
    he_temps = [float(x) for x in args.humaneval_temps.split(",") if x.strip()]
    ar_temps = [float(x) for x in args.antirep_temps.split(",") if x.strip()]

    st_h, health, _ = http_json(args.url, "/health", timeout=15.0)
    if st_h != 200 or not isinstance(health, dict):
        print(f"FATAL: /health returned {st_h}: {health}", file=sys.stderr)
        return 2
    model = args.model or health.get("model") or "DeepSeek-V4.1-Flash"
    max_seq_len = int(health.get("max_seq_len", 32768))
    drafter = health.get("drafter", "unknown")

    print(f"=== g2m Quality Suite | url={args.url} model={model} drafter={drafter} max_seq={max_seq_len} ===", flush=True)
    report: dict[str, Any] = {
        "url": args.url,
        "model": model,
        "drafter": drafter,
        "max_seq_len": max_seq_len,
        "health_before": health,
        "suites": {},
    }

    t_start = time.perf_counter()

    if "smoke" in suites:
        print("\n[1/8] Running Smoke-8 (T=0.0 & T=0.6)...", flush=True)
        r = run_suite_smoke(args.url, model)
        report["suites"]["smoke"] = r
        print(f"  => smoke: {'PASS' if r['passed'] else 'FAIL'} ({r['score']})", flush=True)

    if "antirep" in suites:
        print(f"\n[2/8] Running Anti-Repetition / Long-Gen Sweep (temps={ar_temps})...", flush=True)
        r = run_suite_antirep(args.url, model, ar_temps, quick=args.quick)
        report["suites"]["antirep"] = r
        print(f"  => antirep: {'PASS' if r['passed'] else 'FAIL'} ({r['score']}, clean={r['clean_no_loop']}, eos={r['natural_eos']})", flush=True)

    if "humaneval" in suites:
        he_path = pathlib.Path(args.humaneval)
        if not he_path.exists():
            print(f"  => humaneval: SKIP (missing {he_path})", flush=True)
            report["suites"]["humaneval"] = {"passed": False, "error": f"missing {he_path}"}
        else:
            lim = min(args.humaneval_limit, 40) if args.quick else args.humaneval_limit
            print(f"\n[3/8] Running HumanEval (limit={lim}, C={args.humaneval_concurrency}, temps={he_temps}, "
                  f"tasks={args.humaneval_task_ids or 'all'}, dump_failures={args.dump_failures or 'off'})...", flush=True)
            r = run_suite_humaneval(args.url, model, he_path, lim, he_temps, args.humaneval_concurrency,
                                    dump_failures_path=args.dump_failures, task_ids=args.humaneval_task_ids,
                                    max_tokens=args.humaneval_max_tokens)
            report["suites"]["humaneval"] = r
            print(f"  => humaneval: {'PASS' if r['passed'] else 'FAIL'} | stop_check={r['raw_completions_stop_check']['passed']}", flush=True)

    if "concurrency" in suites:
        print("\n[4/8] Running Multi-Stream Concurrent Isolation (C8 + C32)...", flush=True)
        r = run_suite_concurrency(args.url, model)
        report["suites"]["concurrency"] = r
        print(f"  => concurrency: {'PASS' if r['passed'] else 'FAIL'} "
              f"(C8={r['stages']['C8']['score']}, C32={r['stages']['C32']['score']})", flush=True)

    if "cancel" in suites:
        print("\n[5/8] Running SSE ASCII-Safety + Mid-Stream Cancel + Recovery...", flush=True)
        r = run_suite_cancel_and_sse(args.url, model)
        report["suites"]["cancel"] = r
        print(f"  => cancel: {'PASS' if r['passed'] else 'FAIL'} (recovery='{r['recovery']['text']}')", flush=True)

    if "robustness" in suites:
        print("\n[6/8] Running OpenAI Protocol Robustness & Deterministic Seed...", flush=True)
        r = run_suite_robustness(args.url, model)
        report["suites"]["robustness"] = r
        print(f"  => robustness: {'PASS' if r['passed'] else 'FAIL'} ({r['score']})", flush=True)

    if "longctx" in suites:
        print("\n[7/8] Running Long-Context Needle-in-a-Haystack Recall (4K & 16K)...", flush=True)
        r = run_suite_longctx(args.url, model, max_seq_len)
        report["suites"]["longctx"] = r
        summary = ", ".join(f"{c['prompt_tokens']}tok={'OK' if c['passed'] else 'FAIL'}({c['latency_s']}s)" for c in r["cases"])
        print(f"  => longctx: {'PASS' if r['passed'] else 'FAIL'} ({summary})", flush=True)

    if "thinking" in suites:
        print("\n[8/8] Running DeepSeek-V4.1 Official Thinking Mode (non-stream + SSE)...", flush=True)
        r = run_suite_thinking(args.url, model)
        report["suites"]["thinking"] = r
        print(f"  => thinking: {'PASS' if r['passed'] else 'FAIL'} "
              f"(non={r['non_stream']['passed']}, sse={r['sse_stream']['passed']})", flush=True)

    _, health_after, _ = http_json(args.url, "/health", timeout=15.0)
    report["health_after"] = health_after
    report["wall_s"] = round(time.perf_counter() - t_start, 2)
    report["all_passed"] = all(v.get("passed", False) for v in report["suites"].values())

    if args.output:
        out_p = pathlib.Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved full JSON report -> {out_p}", flush=True)

    print(f"\n=== OVERALL: {'ALL PASS' if report['all_passed'] else 'SOME FAILED'} (wall={report['wall_s']}s, "
          f"avg_tok/step={health_after.get('avg_tok_per_step', 0):.2f}) ===", flush=True)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
