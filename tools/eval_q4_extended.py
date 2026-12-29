#!/usr/bin/env python3
"""Extended Phase Q4 quality gate: multi-step thinking + anti-looping, strict JSON tool-calling, and GPQA-style STEM MCQs.

Pure Python 3 stdlib (zero third-party deps).
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def http_json(
    base_url: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 240.0,
) -> tuple[int, Any, float]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(
        url, data=data, headers=headers, method=("POST" if payload is not None else "GET")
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


def chat_req(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    extra: dict[str, Any] | None = None,
    timeout: float = 240.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if seed is not None:
        body["seed"] = seed
    if extra:
        body.update(extra)
    st, data, dt = http_json(base_url, "/v1/chat/completions", body, timeout=timeout)
    if st != 200 or not isinstance(data, dict):
        return {"ok": False, "status": st, "latency_s": round(dt, 3), "error": str(data)[:400]}
    ch = data["choices"][0]
    msg = ch.get("message", {})
    usage = data.get("usage", {})
    return {
        "ok": True,
        "status": st,
        "latency_s": round(dt, 3),
        "text": msg.get("content", "") or "",
        "reasoning": msg.get("reasoning_content", "") or "",
        "finish_reason": ch.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


def has_ngram_loop(text: str, n: int = 6, max_repeats: int = 6) -> tuple[bool, int]:
    tokens = re.findall(r"\S+", text)
    if len(tokens) < n * max_repeats:
        return False, 0
    counts = collections.Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    top_count = counts.most_common(1)[0][1] if counts else 0
    return top_count >= max_repeats, top_count


def run_extended_thinking(base_url: str, model: str, timeout: float) -> dict[str, Any]:
    tasks = [
        {
            "id": "mod_exp",
            "prompt": "Compute the exact remainder when 7^100 is divided by 13. Show brief steps, and end your final answer with 'ANSWER: <integer>'.",
            "check": lambda txt: bool(re.search(r"ANSWER\s*[:：]\s*9\b", txt)),
        },
        {
            "id": "comb_div4",
            "prompt": "How many 4-digit positive integers formed using distinct digits from {1, 2, 3, 4, 5} are divisible by 4? End with 'ANSWER: <integer>'.",
            "check": lambda txt: bool(re.search(r"ANSWER\s*[:：]\s*24\b", txt)),
        },
        {
            "id": "mislabeled_boxes",
            "prompt": "There are 3 opaque boxes labeled 'Apples', 'Oranges', and 'Both'. Every label is guaranteed wrong. You draw one fruit from the box labeled 'Both' and it is an Apple. What is actually inside the box labeled 'Oranges'? Reply 'ANSWER: Both', 'ANSWER: Apples', or 'ANSWER: Oranges'.",
            "check": lambda txt: bool(re.search(r"ANSWER\s*[:：]\s*Both\b", txt, re.I)),
        },
        {
            "id": "recurrence",
            "prompt": "Given f(0) = 1, f(1) = 3, and f(n) = f(n-1) + 2*f(n-2) for n >= 2, compute f(5). End with 'ANSWER: <integer>'.",
            "check": lambda txt: bool(re.search(r"ANSWER\s*[:：]\s*43\b", txt)),
        },
        {
            "id": "cn_chicken_rabbit",
            "prompt": "今有鸡兔同笼，上有三十五头，下有九十四足。问鸡、兔各几何？请简要推理并在最后一行按格式给出：'ANSWER: 鸡23兔12'（将数字替换为你的结果）。",
            "check": lambda txt: ("23" in txt and "12" in txt),
        },
        {
            "id": "bsearch_bug",
            "prompt": (
                "Find the infinite-loop bug in this Python binary search when target > arr[-1] or hi == lo + 1:\n"
                "```python\n"
                "def bsearch(arr, target):\n"
                "    lo, hi = 0, len(arr) - 1\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if arr[mid] < target:\n"
                "            lo = mid\n"
                "        else:\n"
                "            hi = mid\n"
                "    return lo if arr and arr[lo] == target else -1\n"
                "```\n"
                "State the exact fixed assignment line for `lo` inside the `if` branch."
            ),
            "check": lambda txt: bool(re.search(r"lo\s*=\s*mid\s*\+\s*1", txt)),
        },
    ]

    results = []
    passed_cnt = 0
    loop_cnt = 0
    extra = {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high"}
    for t in tasks:
        r = chat_req(
            base_url,
            model,
            [{"role": "user", "content": t["prompt"]}],
            max_tokens=2048,
            temperature=0.6,
            top_p=0.95,
            seed=42,
            extra=extra,
            timeout=timeout,
        )
        loop_r, max_r = has_ngram_loop(r.get("reasoning", ""))
        loop_c, max_c = has_ngram_loop(r.get("text", ""))
        has_loop = loop_r or loop_c
        if has_loop:
            loop_cnt += 1
        ok = bool(
            r.get("ok")
            and r.get("finish_reason") == "stop"
            and len(r.get("reasoning", "").strip()) >= 20
            and "</think>" not in r.get("text", "")
            and not has_loop
            and t["check"](r.get("text", ""))
        )
        if ok:
            passed_cnt += 1
        results.append({
            "id": t["id"],
            "passed": ok,
            "finish_reason": r.get("finish_reason"),
            "latency_s": r.get("latency_s"),
            "reasoning_chars": len(r.get("reasoning", "")),
            "has_loop": has_loop,
            "max_6gram": max(max_r, max_c),
            "tail": r.get("text", "")[-120:].replace("\n", "\\n"),
        })
    return {
        "passed": passed_cnt >= 5 and loop_cnt == 0,
        "score": f"{passed_cnt}/{len(tasks)}",
        "loop_count": loop_cnt,
        "cases": results,
    }


def _strip_optional_fence(s: str) -> str:
    s = s.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.S)
    return m.group(1).strip() if m else s


def run_json_tool_calling(base_url: str, model: str, timeout: float) -> dict[str, Any]:
    tasks = [
        {
            "id": "weather_call",
            "strict_raw": True,
            "prompt": (
                "Return ONLY a valid raw JSON object (no markdown fences, no commentary) representing a tool call "
                "with keys: \"tool\" set to \"get_weather\", and \"arguments\" set to {\"city\": \"Tokyo\", \"unit\": \"celsius\"}."
            ),
            "check": lambda obj: (
                isinstance(obj, dict)
                and obj.get("tool") == "get_weather"
                and isinstance(obj.get("arguments"), dict)
                and obj["arguments"].get("city") == "Tokyo"
                and obj["arguments"].get("unit") == "celsius"
            ),
        },
        {
            "id": "sql_call",
            "strict_raw": True,
            "prompt": (
                "Output ONLY a valid raw JSON object (no markdown fences) with exact keys: "
                "\"tool\"=\"query_db\", \"table\"=\"orders\", \"filters\"=[{\"col\":\"status\",\"op\":\"=\",\"val\":\"paid\"}], \"limit\"=50 (integer)."
            ),
            "check": lambda obj: (
                isinstance(obj, dict)
                and obj.get("tool") == "query_db"
                and obj.get("table") == "orders"
                and obj.get("limit") == 50
                and isinstance(obj.get("limit"), int)
                and isinstance(obj.get("filters"), list)
                and len(obj["filters"]) == 1
                and obj["filters"][0].get("col") == "status"
            ),
        },
        {
            "id": "cn_profile_extract",
            "strict_raw": True,
            "prompt": (
                "从以下句子提取信息并仅输出合法原始JSON（不要任何解释或代码块标记）：\n"
                "“张伟今年29岁，熟练使用Python和C++，目前在职。”\n"
                "Schema: {\"name\": string, \"age\": int, \"skills\": list[string], \"active\": bool}"
            ),
            "check": lambda obj: (
                isinstance(obj, dict)
                and obj.get("name") == "张伟"
                and obj.get("age") == 29
                and isinstance(obj.get("age"), int)
                and obj.get("active") is True
                and isinstance(obj.get("skills"), list)
                and "Python" in obj["skills"]
                and "C++" in obj["skills"]
            ),
        },
        {
            "id": "batch_calls",
            "strict_raw": True,
            "prompt": (
                "Output ONLY a raw JSON array of 3 objects, each having {\"id\": int (1,2,3), \"fn\": string, \"ok\": true}: "
                "use fn names \"init\", \"run\", \"close\" in order."
            ),
            "check": lambda obj: (
                isinstance(obj, list)
                and len(obj) == 3
                and [x.get("id") for x in obj] == [1, 2, 3]
                and [x.get("fn") for x in obj] == ["init", "run", "close"]
                and all(x.get("ok") is True for x in obj)
            ),
        },
        {
            "id": "order_payload",
            "strict_raw": False,
            "prompt": (
                "Produce a JSON object for an order with keys: "
                "\"symbol\": \"600519.SH\", \"side\": \"BUY\", \"qty\": 100, \"limit_price\": 1520.5, \"dry_run\": true. Output ONLY JSON."
            ),
            "check": lambda obj: (
                isinstance(obj, dict)
                and obj.get("symbol") == "600519.SH"
                and obj.get("side") == "BUY"
                and obj.get("qty") == 100
                and abs(float(obj.get("limit_price", 0)) - 1520.5) < 1e-6
                and obj.get("dry_run") is True
            ),
        },
        {
            "id": "escaped_nested",
            "strict_raw": False,
            "prompt": (
                "Output ONLY a valid JSON object with keys \"msg\" equal to the exact string: He said \"hi\", and \"meta\" equal to {\"lang\": \"zh-CN\", \"ver\": 2}."
            ),
            "check": lambda obj: (
                isinstance(obj, dict)
                and obj.get("msg") == 'He said "hi"'
                and isinstance(obj.get("meta"), dict)
                and obj["meta"].get("lang") == "zh-CN"
                and obj["meta"].get("ver") == 2
            ),
        },
    ]

    results = []
    passed_cnt = 0
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    for t in tasks:
        r = chat_req(
            base_url,
            model,
            [{"role": "user", "content": t["prompt"]}],
            max_tokens=512,
            temperature=0.0,
            extra=extra,
            timeout=timeout,
        )
        raw_txt = r.get("text", "").strip()
        parse_txt = raw_txt if t["strict_raw"] else _strip_optional_fence(raw_txt)
        parsed = None
        parse_ok = False
        schema_ok = False
        try:
            parsed = json.loads(parse_txt)
            parse_ok = True
            schema_ok = bool(t["check"](parsed))
        except Exception:
            parse_ok = False
        ok = bool(r.get("ok") and parse_ok and schema_ok)
        if ok:
            passed_cnt += 1
        results.append({
            "id": t["id"],
            "passed": ok,
            "parse_ok": parse_ok,
            "schema_ok": schema_ok,
            "raw_preview": raw_txt[:120].replace("\n", "\\n"),
        })
    return {
        "passed": passed_cnt == len(tasks),
        "score": f"{passed_cnt}/{len(tasks)}",
        "cases": results,
    }


def _extract_mcq(text: str) -> str | None:
    m = re.findall(r"FINAL\s*[:：]\s*\(?([A-D])\)?", text, re.I)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"(?:Answer|答案)\s*[:：]?\s*\(?([A-D])\)?", text, re.I)
    if m2:
        return m2[-1].upper()
    m3 = re.findall(r"\b([A-D])\b", text.strip()[-40:])
    return m3[-1].upper() if m3 else None


def run_gpqa_stem(base_url: str, model: str, timeout: float) -> dict[str, Any]:
    mcqs = [
        {
            "id": "qm_well",
            "answer": "B",
            "prompt": (
                "A particle is in the ground state of a 1D infinite square potential well of width L. "
                "If the width L is halved to L/2, by what factor does the ground-state energy multiply?\n"
                "A) 2\nB) 4\nC) 1/2\nD) 1/4\n"
                "Think carefully and end with 'FINAL: <A|B|C|D>'."
            ),
        },
        {
            "id": "carnot_eff",
            "answer": "C",
            "prompt": (
                "An ideal Carnot heat engine operates between a hot reservoir at 600 K and a cold reservoir at 300 K. "
                "What is its maximum thermal efficiency?\n"
                "A) 25%\nB) 33.3%\nC) 50%\nD) 66.7%\n"
                "Think carefully and end with 'FINAL: <A|B|C|D>'."
            ),
        },
        {
            "id": "master_thm",
            "answer": "B",
            "prompt": (
                "What is the tight asymptotic bound for the recurrence T(n) = 4*T(n/2) + n^2 * log_2(n)?\n"
                "A) Theta(n^2)\nB) Theta(n^2 * (log n)^2)\nC) Theta(n^2 * log n)\nD) Theta(n^3)\n"
                "Think carefully and end with 'FINAL: <A|B|C|D>'."
            ),
        },
        {
            "id": "bayes_test",
            "answer": "A",
            "prompt": (
                "A disease has 1% prevalence in a population. A diagnostic test has 99% sensitivity and 95% specificity. "
                "If a randomly selected person tests positive, what is the probability they actually have the disease?\n"
                "A) 1/6 (about 16.7%)\nB) 1/2 (50%)\nC) 99/100 (99%)\nD) 1/20 (5%)\n"
                "Think carefully and end with 'FINAL: <A|B|C|D>'."
            ),
        },
        {
            "id": "linalg_trace",
            "answer": "D",
            "prompt": (
                "Suppose a 3x3 real matrix A has eigenvalues 2, -1, and 0. What is the trace of B = A^2 + 3I?\n"
                "A) 5\nB) 8\nC) 11\nD) 14\n"
                "Think carefully and end with 'FINAL: <A|B|C|D>'."
            ),
        },
        {
            "id": "chem_buffer",
            "answer": "C",
            "prompt": (
                "Equal volumes of 0.10 M acetic acid (CH3COOH, pKa = 4.76) and 0.10 M sodium acetate (CH3COONa) are mixed at 25 C. "
                "What is the resulting pH of the buffer solution?\n"
                "A) 2.88\nB) 3.76\nC) 4.76\nD) 5.76\n"
                "Think carefully and end with 'FINAL: <A|B|C|D>'."
            ),
        },
        {
            "id": "info_entropy",
            "answer": "B",
            "prompt": (
                "What is the Shannon entropy H(X) (in bits) of the outcome of rolling a fair 8-sided die?\n"
                "A) 2.0 bits\nB) 3.0 bits\nC) 4.0 bits\nD) 8.0 bits\n"
                "Think carefully and end with 'FINAL: <A|B|C|D>'."
            ),
        },
        {
            "id": "amdahl_law",
            "answer": "A",
            "prompt": (
                "According to Amdahl's Law, if 80% of a program's execution time can be parallelized perfectly across processors "
                "and 20% is strictly sequential, what is the speedup using 4 processors?\n"
                "A) 2.5x\nB) 3.2x\nC) 4.0x\nD) 1.6x\n"
                "Think carefully and end with 'FINAL: <A|B|C|D>'."
            ),
        },
    ]

    results = []
    passed_cnt = 0
    loop_cnt = 0
    extra = {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high"}
    for m in mcqs:
        r = chat_req(
            base_url,
            model,
            [{"role": "user", "content": m["prompt"]}],
            max_tokens=2048,
            temperature=0.6,
            top_p=0.95,
            seed=42,
            extra=extra,
            timeout=timeout,
        )
        loop_r, _ = has_ngram_loop(r.get("reasoning", ""))
        loop_c, _ = has_ngram_loop(r.get("text", ""))
        has_loop = loop_r or loop_c
        if has_loop:
            loop_cnt += 1
        got = _extract_mcq(r.get("text", ""))
        ok = bool(
            r.get("ok")
            and r.get("finish_reason") == "stop"
            and "</think>" not in r.get("text", "")
            and not has_loop
            and got == m["answer"]
        )
        if ok:
            passed_cnt += 1
        results.append({
            "id": m["id"],
            "passed": ok,
            "expected": m["answer"],
            "got": got,
            "has_loop": has_loop,
            "latency_s": r.get("latency_s"),
        })
    return {
        "passed": passed_cnt >= 7 and loop_cnt == 0,
        "score": f"{passed_cnt}/{len(mcqs)}",
        "loop_count": loop_cnt,
        "cases": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--model", default="")
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    st, health, _ = http_json(args.url, "/health", timeout=15.0)
    if st != 200 or not isinstance(health, dict):
        print(f"FATAL: /health returned {st}: {health}", file=sys.stderr)
        return 2
    model = args.model or health.get("model") or "DeepSeek-V4.1-Flash"

    print(f"=== Q4 Extended Suite | url={args.url} model={model} ===", flush=True)
    t0 = time.perf_counter()

    r_think = run_extended_thinking(args.url, model, args.timeout)
    print(f"  [1/3] extended_thinking: {'PASS' if r_think['passed'] else 'FAIL'} "
          f"({r_think['score']}, loops={r_think['loop_count']})", flush=True)

    r_json = run_json_tool_calling(args.url, model, args.timeout)
    print(f"  [2/3] json_tool_calling: {'PASS' if r_json['passed'] else 'FAIL'} ({r_json['score']})", flush=True)

    r_stem = run_gpqa_stem(args.url, model, args.timeout)
    print(f"  [3/3] gpqa_stem:         {'PASS' if r_stem['passed'] else 'FAIL'} "
          f"({r_stem['score']}, loops={r_stem['loop_count']})", flush=True)

    all_passed = bool(r_think["passed"] and r_json["passed"] and r_stem["passed"])
    report = {
        "url": args.url,
        "model": model,
        "wall_s": round(time.perf_counter() - t0, 2),
        "all_passed": all_passed,
        "suites": {
            "extended_thinking": r_think,
            "json_tool_calling": r_json,
            "gpqa_stem": r_stem,
        },
    }
    if args.output:
        p = pathlib.Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved Q4 extended report -> {p}", flush=True)
    print(f"=== Q4 EXTENDED OVERALL: {'ALL PASS' if all_passed else 'FAIL'} (wall={report['wall_s']}s) ===", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
