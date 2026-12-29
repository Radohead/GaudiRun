#!/usr/bin/env python3
"""L2 Continuous-Fidelity Ruler for g2m_server (DeepSeek-V4.1-Flash on Gaudi2).

Pure Python 3 stdlib (zero third-party deps). Measures:
  1) ppl: 1536-token teacher-forced PPL & per-token Δlogprob / argmax match vs CPU Golden Oracle
  2) decode_tf: Decode vs Prefill teacher-forced self-consistency across concurrent prompts
  3) long_tf: Cross-SWA=128 & cross-cb=500 long-sequence decode vs prefill self-consistency
  4) --compare <a.json> <b.json>: Offline Group A vs Group B per-position logprob & argmax comparison
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Any


DECODE_TF_PROMPTS = [
    "Explain in about 150 words how a hash table handles collisions, with one concrete example.",
    "Write a short Python function that merges two sorted lists, then explain its complexity.",
    "Summarize the causes of the French Revolution in five bullet points.",
    "A train leaves at 3:40 pm and the trip takes 2 hours 35 minutes. When does it arrive? Show your steps.",
    "请用约150字简述什么是注意力机制中的KV Cache，并给出一个具体加速效果的例子。",
    "用Python写一个快速排序函数，并分析其平均与最坏时间复杂度。",
]


def http_json(base_url: str, path: str, payload: dict[str, Any] | None = None,
              timeout: float = 600.0) -> tuple[int, Any, float]:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=("POST" if payload is not None else "GET"))
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        return e.code, raw, time.perf_counter() - t0


def get_health(base_url: str) -> dict[str, Any]:
    st, data, _ = http_json(base_url, "/health", timeout=30.0)
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"GET /health failed: status={st} body={data}")
    return data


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


def build_fingerprint_4tuple(
    health: dict[str, Any],
    oracle_path: str | None,
    ppl_res: dict[str, Any] | None,
) -> dict[str, Any]:
    manifest = health.get("effective_manifest") if isinstance(health.get("effective_manifest"), dict) else {}
    oracle_info: dict[str, Any] = {
        "path": oracle_path or "",
        "sha256": _sha256_file(oracle_path),
    }
    if isinstance(ppl_res, dict) and isinstance(ppl_res.get("vs_bf16_oracle"), dict):
        oracle_info["tokens"] = ppl_res["vs_bf16_oracle"].get("tokens")
        oracle_info["oracle_ppl"] = ppl_res["vs_bf16_oracle"].get("oracle_ppl")
    return {
        "commit": str(manifest.get("git_commit", "unknown")),
        "weight_artifact": {
            "weight_dir": str(manifest.get("weight_dir", "")),
            "ckpt_dir": str(manifest.get("ckpt_dir", "")),
            "weight_fingerprint": str(manifest.get("weight_fingerprint", "")),
        },
        "oracle": oracle_info,
        "effective_manifest": manifest,
        "effective_manifest_sha256": _canonical_sha256(manifest),
    }


def evaluate_path_coverage(
    health_before: dict[str, Any],
    health_after: dict[str, Any],
) -> dict[str, Any]:
    cb = health_before.get("path_coverage") if isinstance(health_before.get("path_coverage"), dict) else {}
    ca = health_after.get("path_coverage") if isinstance(health_after.get("path_coverage"), dict) else {}
    app = ca.get("applicable") if isinstance(ca.get("applicable"), dict) else {}

    def _delta(k: str) -> int:
        return max(0, int(ca.get(k, 0)) - int(cb.get(k, 0)))

    deltas = {
        "verify_b6_steps": _delta("verify_b6_steps"),
        "verify_b12_steps": _delta("verify_b12_steps"),
        "verify_t6_steps": _delta("verify_t6_steps"),
        "verify_t12_steps": _delta("verify_t12_steps"),
        "verify_t24p_steps": _delta("verify_t24p_steps"),
        "pf_attn_fp8_sp_calls": _delta("pf_attn_fp8_sp_calls"),
        "two_stage_lmhead_calls": _delta("two_stage_lmhead_calls"),
        "bf16_full_lmhead_calls": _delta("bf16_full_lmhead_calls"),
    }
    gated_map = [
        ("verify_b6", "verify_b6_steps"),
        ("verify_b12", "verify_b12_steps"),
        ("verify_t6", "verify_t6_steps"),
        ("verify_t12", "verify_t12_steps"),
        ("pf_attn_fp8_sp", "pf_attn_fp8_sp_calls"),
        ("two_stage_lmhead", "two_stage_lmhead_calls"),
    ]
    statuses: dict[str, str] = {}
    uncovered: list[str] = []
    if not ca:
        for name, _ in gated_map:
            statuses[name] = "UNCOVERED"
            uncovered.append(name)
        return {
            "passed": False,
            "present": False,
            "deltas": deltas,
            "statuses": statuses,
            "uncovered_paths": uncovered,
        }

    for name, key in gated_map:
        is_app = bool(app.get(name, False))
        if not is_app:
            statuses[name] = "N/A"
        elif deltas[key] > 0:
            statuses[name] = "COVERED"
        else:
            statuses[name] = "UNCOVERED"
            uncovered.append(name)

    return {
        "passed": len(uncovered) == 0,
        "present": True,
        "deltas": deltas,
        "statuses": statuses,
        "uncovered_paths": uncovered,
    }


def make_sp_probe_ids(base_url: str, target_len: int) -> list[int]:
    if target_len <= 0:
        return []
    # Build a unique, non-cached open-ended technical prompt >= target_len tokens that reliably generates >= 48 tokens.
    lines = [
        "SP_COVERAGE_PROBE_HEADER: Review the following distributed systems log entries and architecture notes.\n"
    ]
    approx_chars = int(target_len * 4.4)
    idx = 0
    while sum(len(x) for x in lines) < approx_chars:
        lines.append(
            f"[entry {idx:04d}] ring_slot={idx % 64} page_id={(idx * 37 + 11) % 4096} "
            f"status=active throughput_mbps={900 + (idx * 13) % 300} checksum=0x{(idx * 2654435761) & 0xffffffff:08x}\n"
        )
        idx += 1
    lines.append(
        "\nQuestion: Based on the log pattern above, write a clear 150-word technical explanation of how "
        "paged KV cache allocation, sequence-parallel attention, and speculative verification interact."
    )
    ids = tokenize_chat(base_url, "".join(lines))
    # Ensure exact >= target_len length while preserving the chat suffix (last 64 tokens).
    if len(ids) < target_len:
        pad_toks = tokenize_chat(
            base_url,
            "".join(
                f"[extra {k:04d}] kv_block={k % 512} epoch={k // 16} ok=1\n"
                for k in range(max(64, (target_len - len(ids)) // 8 + 16))
            ),
        )
        keep_tail = min(64, len(ids))
        head = ids[:-keep_tail]
        tail = ids[-keep_tail:]
        need = target_len - len(ids)
        mid = (pad_toks[1:-1] if len(pad_toks) > 2 else pad_toks)
        while len(head) + len(tail) < target_len and mid:
            take = min(len(mid), target_len - len(head) - len(tail))
            head.extend(mid[:take])
        ids = head + tail
    elif len(ids) > target_len + 128:
        keep_tail = min(64, len(ids))
        ids = ids[: target_len - keep_tail] + ids[-keep_tail:]
    return ids


def get_model_name(base_url: str) -> str:
    st, data, _ = http_json(base_url, "/v1/models", timeout=30.0)
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"GET /v1/models failed: status={st} body={data}")
    return data["data"][0]["id"]


def post_ok(base_url: str, path: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    st, data, _ = http_json(base_url, path, payload, timeout=timeout)
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"POST {path} failed: status={st} body={str(data)[:400]}")
    return data


def score_prompt_logprobs(base_url: str, model: str, ids: list[int], level: int = 1) -> list[dict[str, Any] | None]:
    r = post_ok(
        base_url,
        "/v1/completions",
        {
            "model": model,
            "prompt": ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": level,
        },
        timeout=900.0,
    )
    return r["choices"][0]["prompt_logprobs"]


def compare_against_oracle(server_nll: list[float], server_top1_ids: list[int],
                           oracle: dict[str, Any], tol_ppl: float, tol_dlp: float, tol_argmax_pct: float) -> dict[str, Any]:
    ref_nll = oracle["nll"][: len(server_nll)]
    ref_argmax = oracle.get("argmax_ids", [])[: len(server_nll)]
    server_ppl = math.exp(sum(server_nll) / max(1, len(server_nll)))
    oracle_ppl = math.exp(sum(ref_nll) / max(1, len(ref_nll)))
    abs_diffs = [abs(a - b) for a, b in zip(server_nll, ref_nll)]
    mean_abs_dlp = sum(abs_diffs) / max(1, len(abs_diffs))
    max_abs_dlp = max(abs_diffs) if abs_diffs else 0.0
    delta_ppl = server_ppl - oracle_ppl

    argmax_mismatch = None
    argmax_mismatch_pct = None
    if ref_argmax and len(ref_argmax) == len(server_top1_ids):
        argmax_mismatch = sum(1 for a, b in zip(server_top1_ids, ref_argmax) if int(a) != int(b))
        argmax_mismatch_pct = 100.0 * argmax_mismatch / max(1, len(ref_argmax))

    passed = (
        len(server_nll) > 0
        and len(server_nll) == len(ref_nll)
        and abs(delta_ppl) <= tol_ppl
        and mean_abs_dlp <= tol_dlp
        and (argmax_mismatch_pct is None or argmax_mismatch_pct <= tol_argmax_pct)
    )
    return {
        "passed": passed,
        "tokens": len(server_nll),
        "server_ppl": round(server_ppl, 6),
        "oracle_ppl": round(oracle_ppl, 6),
        "delta_ppl": round(delta_ppl, 6),
        "abs_delta_ppl": round(abs(delta_ppl), 6),
        "mean_abs_dlp": round(mean_abs_dlp, 6),
        "max_abs_dlp": round(max_abs_dlp, 6),
        "argmax_mismatch_count": argmax_mismatch,
        "argmax_mismatch_pct": round(argmax_mismatch_pct, 4) if argmax_mismatch_pct is not None else None,
    }


def run_ppl_suite(base_url: str, model: str, oracle_path: str | None, oracle_mxfp8_path: str | None,
                  ids_only_path: str | None, tol_ppl: float, tol_dlp: float, tol_argmax_pct: float) -> dict[str, Any]:
    src_path = ids_only_path if ids_only_path else oracle_path
    assert src_path is not None
    with open(src_path, "r", encoding="utf-8") as f:
        src_obj = json.load(f)
    ids = [int(x) for x in src_obj["ids"]]

    t0 = time.perf_counter()
    pl = score_prompt_logprobs(base_url, model, ids, level=1)
    dt = time.perf_counter() - t0

    server_nll: list[float] = []
    server_lps: list[float] = []
    server_top1_ids: list[int] = []
    server_ranks: list[int] = []
    missing = 0
    for i, entry in enumerate(pl[1:], start=1):
        tgt = str(ids[i])
        if not entry or tgt not in entry:
            missing += 1
            continue
        tgt_info = entry[tgt]
        lp = float(tgt_info["logprob"])
        server_lps.append(lp)
        server_nll.append(-lp)
        server_ranks.append(int(tgt_info.get("rank", 0)))
        top1_tok = min(entry.items(), key=lambda kv: (int(kv[1].get("rank", 1 << 30)), int(kv[0])))[0]
        server_top1_ids.append(int(top1_tok))

    server_ppl = math.exp(sum(server_nll) / max(1, len(server_nll))) if server_nll else float("nan")
    res: dict[str, Any] = {
        "passed": (missing == 0 and math.isfinite(server_ppl) and len(server_nll) == len(ids) - 1),
        "seconds": round(dt, 2),
        "tokens": len(server_nll),
        "missing": missing,
        "server_ppl": round(server_ppl, 6) if math.isfinite(server_ppl) else None,
        "per_pos_logprob": [round(x, 6) for x in server_lps],
        "per_pos_top1_id": server_top1_ids,
        "per_pos_rank": server_ranks,
    }

    if not ids_only_path:
        primary = compare_against_oracle(server_nll, server_top1_ids, src_obj, tol_ppl, tol_dlp, tol_argmax_pct)
        primary["missing"] = missing
        primary["passed"] = primary["passed"] and (missing == 0)
        res["vs_bf16_oracle"] = primary
        res["passed"] = primary["passed"]

        if oracle_mxfp8_path and pathlib.Path(oracle_mxfp8_path).exists():
            with open(oracle_mxfp8_path, "r", encoding="utf-8") as f:
                oracle_mxfp8 = json.load(f)
            res["vs_mxfp8_oracle"] = compare_against_oracle(
                server_nll, server_top1_ids, oracle_mxfp8, tol_ppl, tol_dlp, tol_argmax_pct
            )

    return res


def tokenize_chat(base_url: str, text: str) -> list[int]:
    r = post_ok(
        base_url,
        "/tokenize",
        {"messages": [{"role": "user", "content": text}], "chat_template_kwargs": {"thinking": False}},
        timeout=60.0,
    )
    return [int(x) for x in r["tokens"]]


def generate_with_logprobs(base_url: str, model: str, ids: list[int], max_tokens: int) -> tuple[list[int], list[float]]:
    r = post_ok(
        base_url,
        "/v1/completions",
        {
            "model": model,
            "prompt": ids,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "logprobs": 1,
            "return_tokens_as_token_ids": True,
        },
        timeout=600.0,
    )
    lp = r["choices"][0]["logprobs"]
    gen_ids = [int(x) for x in lp["token_ids"]]
    gen_lps = [float(x) for x in lp["token_logprobs"]]
    return gen_ids, gen_lps


def eval_decode_vs_prefill(base_url: str, model: str, prompt_ids_list: list[list[int]], max_tokens: int,
                           concurrency: int, tol_dlp: float, tol_off_pct: float, tol_max_gap: float) -> dict[str, Any]:
    gens: list[tuple[list[int], list[float]] | None] = [None] * len(prompt_ids_list)

    def _run_one(idx: int) -> tuple[int, tuple[list[int], list[float]]]:
        return idx, generate_with_logprobs(base_url, model, prompt_ids_list[idx], max_tokens)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = [ex.submit(_run_one, i) for i in range(len(prompt_ids_list))]
        for fut in concurrent.futures.as_completed(futs):
            idx, res = fut.result()
            gens[idx] = res

    total = 0
    off_top = 0
    sum_d = 0.0
    worst = 0.0
    max_gap = 0.0
    per_prompt = []

    for i, item in enumerate(gens):
        assert item is not None
        gen_ids, dec_lps = item
        p_ids = prompt_ids_list[i]
        pl = score_prompt_logprobs(base_url, model, p_ids + gen_ids, level=1)
        diffs: list[float] = []
        bad: list[tuple[int, int, float, int, int]] = []
        for k, (tid, dlp) in enumerate(zip(gen_ids, dec_lps)):
            entry = pl[len(p_ids) + k]
            if not entry or str(tid) not in entry:
                raise RuntimeError(f"missing prompt_logprob at gen offset {k} for token {tid}")
            info = entry[str(tid)]
            plp = float(info["logprob"])
            rk = int(info["rank"])
            top1_tok = int(min(entry.items(), key=lambda kv: (int(kv[1].get("rank", 1 << 30)), int(kv[0])))[0])
            top_lp = max(float(v["logprob"]) for v in entry.values())
            gap = max(0.0, top_lp - plp)
            d = abs(dlp - plp)
            diffs.append(d)
            if rk != 1:
                bad.append((k, rk, round(gap, 4), int(tid), top1_tok))
                max_gap = max(max_gap, gap)
        total += len(gen_ids)
        off_top += len(bad)
        sum_d += sum(diffs)
        worst = max(worst, max(diffs) if diffs else 0.0)
        per_prompt.append({
            "prompt_idx": i,
            "prompt_tokens": len(p_ids),
            "gen_tokens": len(gen_ids),
            "mean_abs_dlp": round(sum(diffs) / max(1, len(diffs)), 6),
            "off_argmax": len(bad),
            "sample_off_argmax": bad[:10],
        })

    mean_dlp = sum_d / max(1, total)
    off_pct = 100.0 * off_top / max(1, total)
    passed = (total > 0) and (mean_dlp <= tol_dlp) and (off_pct <= tol_off_pct) and (max_gap < tol_max_gap)
    return {
        "passed": passed,
        "tokens": total,
        "mean_abs_dlp": round(mean_dlp, 6),
        "worst_abs_dlp": round(worst, 6),
        "off_argmax_count": off_top,
        "off_argmax_pct": round(off_pct, 4),
        "max_gap": round(max_gap, 4),
        "per_prompt": per_prompt,
    }


def _extract_ppl(ppl_section: dict[str, Any]) -> float:
    if ppl_section.get("server_ppl") is not None:
        return float(ppl_section["server_ppl"])
    return float(ppl_section["vs_bf16_oracle"]["server_ppl"])


def compare_reports(path_a: str, path_b: str) -> int:
    with open(path_a, "r", encoding="utf-8") as f:
        ra = json.load(f)
    with open(path_b, "r", encoding="utf-8") as f:
        rb = json.load(f)
    pa = ra["ppl"]
    pb = rb["ppl"]
    lps_a = pa["per_pos_logprob"]
    lps_b = pb["per_pos_logprob"]
    top_a = pa["per_pos_top1_id"]
    top_b = pb["per_pos_top1_id"]
    n = min(len(lps_a), len(lps_b))
    diffs = [abs(a - b) for a, b in zip(lps_a[:n], lps_b[:n])]
    agree = sum(1 for a, b in zip(top_a[:n], top_b[:n]) if int(a) == int(b))
    ppl_a = _extract_ppl(pa)
    ppl_b = _extract_ppl(pb)
    out = {
        "tokens": n,
        "group_a_ppl": ppl_a,
        "group_b_ppl": ppl_b,
        "delta_ppl_a_minus_b": round(ppl_a - ppl_b, 6),
        "mean_abs_dlp_a_vs_b": round(sum(diffs) / max(1, n), 6),
        "max_abs_dlp_a_vs_b": round(max(diffs) if diffs else 0.0, 6),
        "argmax_agree_count": agree,
        "argmax_agree_pct": round(100.0 * agree / max(1, n), 4),
        "argmax_diff_count": n - agree,
    }
    print(json.dumps(out, indent=2))
    return 0


def score_offline_report(report_path: str, oracle_path: str, oracle_mxfp8_path: str | None,
                         tol_ppl: float, tol_dlp: float, tol_argmax_pct: float) -> int:
    with open(report_path, "r", encoding="utf-8") as f:
        rep = json.load(f)
    with open(oracle_path, "r", encoding="utf-8") as f:
        oracle_bf16 = json.load(f)
    ppl_sec = rep["ppl"]
    server_nll = [-float(x) for x in ppl_sec["per_pos_logprob"]]
    server_top1_ids = [int(x) for x in ppl_sec["per_pos_top1_id"]]
    missing = int(ppl_sec.get("missing", 0))

    primary = compare_against_oracle(server_nll, server_top1_ids, oracle_bf16, tol_ppl, tol_dlp, tol_argmax_pct)
    primary["missing"] = missing
    primary["passed"] = primary["passed"] and (missing == 0)
    ppl_sec["vs_bf16_oracle"] = primary
    ppl_sec["passed"] = primary["passed"]
    print(
        f"[score_offline] {report_path} | server={primary['server_ppl']:.6f} vs bf16_oracle={primary['oracle_ppl']:.6f} "
        f"(delta={primary['delta_ppl']:+.6f}, mean|dlp|={primary['mean_abs_dlp']:.6f}, "
        f"argmax_off={primary['argmax_mismatch_count']}/{primary['tokens']} [{primary['argmax_mismatch_pct']}%]) "
        f"-> {'PASS' if primary['passed'] else 'FAIL'}"
    )

    if oracle_mxfp8_path and pathlib.Path(oracle_mxfp8_path).exists():
        with open(oracle_mxfp8_path, "r", encoding="utf-8") as f:
            oracle_mxfp8 = json.load(f)
        m8 = compare_against_oracle(server_nll, server_top1_ids, oracle_mxfp8, tol_ppl, tol_dlp, tol_argmax_pct)
        ppl_sec["vs_mxfp8_oracle"] = m8
        print(
            f"[score_offline] {report_path} | server={m8['server_ppl']:.6f} vs mxfp8_oracle={m8['oracle_ppl']:.6f} "
            f"(delta={m8['delta_ppl']:+.6f}, mean|dlp|={m8['mean_abs_dlp']:.6f}, "
            f"argmax_off={m8['argmax_mismatch_count']}/{m8['tokens']} [{m8['argmax_mismatch_pct']}%])"
        )

    rep["passed"] = bool(ppl_sec["passed"] and rep["decode_tf"]["passed"] and rep["long_tf"]["passed"])
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    return 0 if rep["passed"] else 1


def run_self_test() -> int:
    base_h = {
        "effective_manifest": {
            "git_commit": "abc1234",
            "topology": "DP2xTP4xEP8",
            "comm_backend": "hcl",
            "pf_attn_fp8": 2,
            "use_two_stage_lmhead": True,
            "weight_dir": "/dev/shm/g2m/dsv41_ep8",
            "ckpt_dir": "/mnt/dsv41/DeepSeek-V4.1-Flash",
            "weight_fingerprint": "0123456789abcdef",
        },
        "path_coverage": {
            "verify_b6_steps": 0,
            "verify_b12_steps": 0,
            "verify_t6_steps": 10,
            "verify_t12_steps": 5,
            "verify_t24p_steps": 2,
            "pf_attn_fp8_sp_calls": 0,
            "two_stage_lmhead_calls": 15,
            "bf16_full_lmhead_calls": 4,
            "applicable": {
                "verify_b6": True,
                "verify_b12": True,
                "verify_t6": True,
                "verify_t12": True,
                "pf_attn_fp8_sp": True,
                "two_stage_lmhead": True,
            },
        },
    }
    # 1. Prove-RED: 0-hit pf_attn_fp8_sp must fail with [UNCOVERED]
    after_uncov = json.loads(json.dumps(base_h))
    after_uncov["path_coverage"]["verify_b6_steps"] = 4
    after_uncov["path_coverage"]["verify_b12_steps"] = 3
    after_uncov["path_coverage"]["verify_t6_steps"] = 20
    after_uncov["path_coverage"]["verify_t12_steps"] = 8
    after_uncov["path_coverage"]["two_stage_lmhead_calls"] = 28
    rec = evaluate_path_coverage(base_h, after_uncov)
    assert not rec["passed"], f"expected RED on 0-hit pf_attn_fp8_sp, got {rec}"
    assert rec["statuses"]["pf_attn_fp8_sp"] == "UNCOVERED"
    assert "pf_attn_fp8_sp" in rec["uncovered_paths"]
    print("  [PASS] self-test 1: 0-hit pf_attn_fp8_sp -> [UNCOVERED] RED")

    # 2. Prove-RED: 0-hit verify_t12 (8c DP8 C=4 B_local=1 blindspot) must fail with [UNCOVERED]
    after_t12 = json.loads(json.dumps(after_uncov))
    after_t12["path_coverage"]["verify_t12_steps"] = 5  # delta == 0
    after_t12["path_coverage"]["pf_attn_fp8_sp_calls"] = 16
    rec = evaluate_path_coverage(base_h, after_t12)
    assert not rec["passed"] and "verify_t12" in rec["uncovered_paths"]
    print("  [PASS] self-test 2: 0-hit verify_t12 -> [UNCOVERED] RED")

    # 3. Prove-RED: 0-hit two_stage_lmhead must fail with [UNCOVERED]
    after_lm2 = json.loads(json.dumps(after_uncov))
    after_lm2["path_coverage"]["pf_attn_fp8_sp_calls"] = 16
    after_lm2["path_coverage"]["two_stage_lmhead_calls"] = 15  # delta == 0
    rec = evaluate_path_coverage(base_h, after_lm2)
    assert not rec["passed"] and "two_stage_lmhead" in rec["uncovered_paths"]
    print("  [PASS] self-test 3: 0-hit two_stage_lmhead -> [UNCOVERED] RED")

    # 4. Prove-RED: 0-hit verify_b6 / verify_b12 on TP4 must fail with [UNCOVERED]
    after_b6 = json.loads(json.dumps(after_uncov))
    after_b6["path_coverage"]["pf_attn_fp8_sp_calls"] = 16
    after_b6["path_coverage"]["verify_b6_steps"] = 0
    rec = evaluate_path_coverage(base_h, after_b6)
    assert not rec["passed"] and "verify_b6" in rec["uncovered_paths"]
    print("  [PASS] self-test 4: 0-hit verify_b6 -> [UNCOVERED] RED")

    after_b12 = json.loads(json.dumps(after_uncov))
    after_b12["path_coverage"]["pf_attn_fp8_sp_calls"] = 16
    after_b12["path_coverage"]["verify_b12_steps"] = 0
    rec = evaluate_path_coverage(base_h, after_b12)
    assert not rec["passed"] and "verify_b12" in rec["uncovered_paths"]
    print("  [PASS] self-test 5: 0-hit verify_b12 -> [UNCOVERED] RED")

    # 6. Prove-GREEN: all applicable paths hit -> PASS
    after_ok = json.loads(json.dumps(after_uncov))
    after_ok["path_coverage"]["pf_attn_fp8_sp_calls"] = 16
    rec = evaluate_path_coverage(base_h, after_ok)
    assert rec["passed"] and rec["uncovered_paths"] == []
    print("  [PASS] self-test 6: all applicable fast paths hit -> COVERED GREEN")

    # 7. Non-applicable path with 0 hits -> N/A GREEN
    after_na = json.loads(json.dumps(after_uncov))
    after_na["path_coverage"]["applicable"]["pf_attn_fp8_sp"] = False
    rec = evaluate_path_coverage(base_h, after_na)
    assert rec["passed"] and rec["statuses"]["pf_attn_fp8_sp"] == "N/A"
    print("  [PASS] self-test 7: non-applicable path with 0 hits -> N/A GREEN")

    # 8. Prove-RED: single-scalar PPL cancellation trap (delta_ppl ~= 0 but mean|dlp| > 0.045) must FAIL!
    oracle_syn = {"nll": [0.5] * 20, "argmax_ids": list(range(20))}
    server_nll_cancel = [0.5 + (0.08 if i % 2 == 0 else -0.08) for i in range(20)]
    cmp = compare_against_oracle(server_nll_cancel, list(range(20)), oracle_syn, 0.015, 0.045, 2.0)
    assert abs(cmp["delta_ppl"]) < 0.001 and not cmp["passed"], f"cancellation trap must fail RED: {cmp}"
    print("  [PASS] self-test 8: PPL sign-cancellation trap (delta_ppl=0, mean|dlp|=0.08) -> RED")

    # 9. 4-tuple fingerprint stability
    fp1 = build_fingerprint_4tuple(base_h, "", None)
    fp2 = build_fingerprint_4tuple(base_h, "", None)
    assert fp1["commit"] == "abc1234"
    assert fp1["effective_manifest_sha256"] == fp2["effective_manifest_sha256"]
    assert len(fp1["effective_manifest_sha256"]) == 64
    print("  [PASS] self-test 9: 4-tuple fingerprint canonical hash stable")

    print("[ALL PASS] eval_ppl_logprob.py --self-test (9/9 cases verified!)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run offline prove-RED/GREEN coverage & oracle self-tests")
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--oracle", default="/dev/shm/g2m/oracle_ppl_bf16_v41.json")
    ap.add_argument("--oracle-mxfp8", default="/dev/shm/g2m/oracle_ppl_mxfp8_v41.json")
    ap.add_argument("--ids-only", default="", help="Score prompt_logprobs on ids JSON without CPU oracle")
    ap.add_argument("--score-offline", default="", help="Score an existing report JSON offline against --oracle")
    ap.add_argument("--concurrent", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--long-prefix", type=int, default=540)
    ap.add_argument("--long-gen", type=int, default=160)
    ap.add_argument("--sp-probe-len", type=int, default=0,
                    help="Optional >=4096-token SP4/SP8 pf_attn_fp8_=2 decode-vs-prefill probe length (e.g. 4608)")
    ap.add_argument("--sp-probe-gen", type=int, default=48, help="Generated tokens for --sp-probe-len (default 48)")
    ap.add_argument("--t12-probe", action="store_true",
                    help="Run a short 2*dp_size concurrent decode probe if verify_t12_steps_delta==0")
    ap.add_argument("--b6-b12-probe", action="store_true",
                    help="Run short 6*dp_size and 12*dp_size concurrent decode waves if verify_b6/b12 are applicable & 0-hit")
    ap.add_argument("--check-coverage", action="store_true",
                    help="Fail RED if any enabled applicable fast path has 0 runtime hits ([UNCOVERED])")
    ap.add_argument("--dump-decode-diffs", action="store_true",
                    help="Print per-prompt off-argmax token details for DECODE-TF")
    ap.add_argument("--tol-ppl", type=float, default=0.015)
    ap.add_argument("--tol-ppl-dlp", type=float, default=0.045)
    ap.add_argument("--tol-dlp", type=float, default=0.025)
    ap.add_argument("--tol-long-dlp", type=float, default=0.045)
    ap.add_argument("--tol-argmax-pct", type=float, default=2.0)
    ap.add_argument("--tol-long-argmax-pct", type=float, default=7.0)
    ap.add_argument("--tol-max-gap", type=float, default=2.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"))
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.compare:
        return compare_reports(args.compare[0], args.compare[1])
    if args.score_offline:
        return score_offline_report(args.score_offline, args.oracle, args.oracle_mxfp8,
                                    args.tol_ppl, args.tol_ppl_dlp, args.tol_argmax_pct)

    health_before = get_health(args.url)
    model = get_model_name(args.url)
    print(f"[eval_ppl_logprob] target={args.url} model={model}", flush=True)

    ids_only_path = args.ids_only or None
    ppl_res = run_ppl_suite(args.url, model, args.oracle, args.oracle_mxfp8, ids_only_path,
                            args.tol_ppl, args.tol_ppl_dlp, args.tol_argmax_pct)
    if ids_only_path:
        print(
            f"  [PPL ids-only] server_ppl={ppl_res['server_ppl']} tokens={ppl_res['tokens']} "
            f"missing={ppl_res['missing']} ({ppl_res['seconds']}s) -> {'PASS' if ppl_res['passed'] else 'FAIL'}",
            flush=True,
        )
    else:
        bf16_cmp = ppl_res["vs_bf16_oracle"]
        print(
            f"  [PPL] server={bf16_cmp['server_ppl']:.6f} vs bf16_oracle={bf16_cmp['oracle_ppl']:.6f} "
            f"(delta={bf16_cmp['delta_ppl']:+.6f}, mean|dlp|={bf16_cmp['mean_abs_dlp']:.6f}, "
            f"argmax_off={bf16_cmp['argmax_mismatch_count']}/{bf16_cmp['tokens']} [{bf16_cmp['argmax_mismatch_pct']}%], "
            f"missing={ppl_res['missing']}) -> {'PASS' if ppl_res['passed'] else 'FAIL'}",
            flush=True,
        )
        if "vs_mxfp8_oracle" in ppl_res:
            m8 = ppl_res["vs_mxfp8_oracle"]
            print(
                f"  [PPL vs MXFP8 Oracle] server={m8['server_ppl']:.6f} vs mxfp8_oracle={m8['oracle_ppl']:.6f} "
                f"(delta={m8['delta_ppl']:+.6f}, mean|dlp|={m8['mean_abs_dlp']:.6f}, "
                f"argmax_off={m8['argmax_mismatch_count']}/{m8['tokens']} [{m8['argmax_mismatch_pct']}%])",
                flush=True,
            )

    prompt_ids_list = [tokenize_chat(args.url, p) for p in DECODE_TF_PROMPTS]
    decode_tf_res = eval_decode_vs_prefill(
        args.url, model, prompt_ids_list, args.max_tokens, args.concurrent,
        args.tol_dlp, args.tol_argmax_pct, args.tol_max_gap,
    )
    print(
        f"  [DECODE-TF] tokens={decode_tf_res['tokens']} mean|dlp|={decode_tf_res['mean_abs_dlp']:.6f} "
        f"off_argmax={decode_tf_res['off_argmax_count']}/{decode_tf_res['tokens']} ({decode_tf_res['off_argmax_pct']}%) "
        f"max_gap={decode_tf_res['max_gap']:.4f} -> {'PASS' if decode_tf_res['passed'] else 'FAIL'}",
        flush=True,
    )
    if args.dump_decode_diffs:
        for pp in decode_tf_res["per_prompt"]:
            print(
                f"    p{pp['prompt_idx']}: ptok={pp['prompt_tokens']} gen={pp['gen_tokens']} "
                f"mean|dlp|={pp['mean_abs_dlp']:.6f} off={pp['off_argmax']} sample={pp['sample_off_argmax']}",
                flush=True,
            )

    long_src_path = ids_only_path if ids_only_path else args.oracle
    with open(long_src_path, "r", encoding="utf-8") as f:
        full_ids = [int(x) for x in json.load(f)["ids"]]
    long_src = full_ids[: args.long_prefix]
    long_tf_res = eval_decode_vs_prefill(
        args.url, model, [long_src], args.long_gen, 1,
        args.tol_long_dlp, args.tol_long_argmax_pct, args.tol_max_gap,
    )
    print(
        f"  [LONG-TF pos={args.long_prefix}..{args.long_prefix + args.long_gen}] "
        f"tokens={long_tf_res['tokens']} mean|dlp|={long_tf_res['mean_abs_dlp']:.6f} "
        f"off_argmax={long_tf_res['off_argmax_count']}/{long_tf_res['tokens']} ({long_tf_res['off_argmax_pct']}%) "
        f"max_gap={long_tf_res['max_gap']:.4f} -> {'PASS' if long_tf_res['passed'] else 'FAIL'}",
        flush=True,
    )

    sp_tf_res: dict[str, Any] | None = None
    if args.sp_probe_len > 0:
        sp_ids = make_sp_probe_ids(args.url, args.sp_probe_len)
        sp_tf_res = eval_decode_vs_prefill(
            args.url, model, [sp_ids], args.sp_probe_gen, 1,
            args.tol_long_dlp, args.tol_long_argmax_pct, args.tol_max_gap,
        )
        print(
            f"  [SP-TF pos={len(sp_ids)}..{len(sp_ids) + args.sp_probe_gen}] "
            f"tokens={sp_tf_res['tokens']} mean|dlp|={sp_tf_res['mean_abs_dlp']:.6f} "
            f"off_argmax={sp_tf_res['off_argmax_count']}/{sp_tf_res['tokens']} ({sp_tf_res['off_argmax_pct']}%) "
            f"max_gap={sp_tf_res['max_gap']:.4f} -> {'PASS' if sp_tf_res['passed'] else 'FAIL'}",
            flush=True,
        )

    b6_b12_res: dict[str, Any] = {}
    if args.b6_b12_probe:
        for b_target, key_name in ((6, "verify_b6"), (12, "verify_b12")):
            h_mid = get_health(args.url)
            mid_cov = evaluate_path_coverage(health_before, h_mid)
            if mid_cov["statuses"].get(key_name) == "UNCOVERED":
                em = h_mid.get("effective_manifest") if isinstance(h_mid.get("effective_manifest"), dict) else {}
                dp_sz = max(1, int(em.get("dp_size", h_mid.get("dp_size", 1))))
                n_conc = b_target * dp_sz
                # Balanced DECODE_TF_PROMPTS mix (with tiny unique tag only when n_conc > len(DECODE_TF_PROMPTS)
                # so B=6/12/24 never dedup-coalesce and all B slots overlap in pure decode with max_tokens=48).
                b_prompts = [
                    tokenize_chat(
                        args.url,
                        DECODE_TF_PROMPTS[i % len(DECODE_TF_PROMPTS)]
                        if i < len(DECODE_TF_PROMPTS)
                        else f"[Case #{i + 1}] {DECODE_TF_PROMPTS[i % len(DECODE_TF_PROMPTS)]}",
                    )
                    for i in range(n_conc)
                ]
                bres = eval_decode_vs_prefill(
                    args.url, model, b_prompts, 48, n_conc,
                    args.tol_dlp, args.tol_argmax_pct, args.tol_max_gap,
                )
                b6_b12_res[key_name] = bres
                print(
                    f"  [B{b_target}-PROBE conc={n_conc} ({b_target}*dp={dp_sz})] "
                    f"tokens={bres['tokens']} mean|dlp|={bres['mean_abs_dlp']:.6f} "
                    f"off_argmax={bres['off_argmax_count']}/{bres['tokens']} ({bres['off_argmax_pct']}%) "
                    f"max_gap={bres['max_gap']:.4f} -> {'PASS' if bres['passed'] else 'FAIL'}",
                    flush=True,
                )

    t12_tf_res: dict[str, Any] | None = None
    if args.t12_probe:
        h_mid = get_health(args.url)
        mid_cov = evaluate_path_coverage(health_before, h_mid)
        if mid_cov["statuses"].get("verify_t12") == "UNCOVERED":
            em = h_mid.get("effective_manifest") if isinstance(h_mid.get("effective_manifest"), dict) else {}
            dp_sz = max(1, int(em.get("dp_size", h_mid.get("dp_size", 1))))
            n_conc = max(2, 2 * dp_sz)
            t12_prompts = [prompt_ids_list[i % len(prompt_ids_list)] for i in range(n_conc)]
            t12_tf_res = eval_decode_vs_prefill(
                args.url, model, t12_prompts, 24, n_conc,
                args.tol_dlp, args.tol_argmax_pct, args.tol_max_gap,
            )
            print(
                f"  [T12-PROBE conc={n_conc} (2*dp={dp_sz})] "
                f"tokens={t12_tf_res['tokens']} mean|dlp|={t12_tf_res['mean_abs_dlp']:.6f} "
                f"off_argmax={t12_tf_res['off_argmax_count']}/{t12_tf_res['tokens']} ({t12_tf_res['off_argmax_pct']}%) "
                f"max_gap={t12_tf_res['max_gap']:.4f} -> {'PASS' if t12_tf_res['passed'] else 'FAIL'}",
                flush=True,
            )

    health_after = get_health(args.url)
    fp_4tuple = build_fingerprint_4tuple(health_after, None if ids_only_path else args.oracle, ppl_res)
    cov_receipt = evaluate_path_coverage(health_before, health_after)
    print(
        f"  [COVERAGE] b6={cov_receipt['deltas']['verify_b6_steps']}({cov_receipt['statuses']['verify_b6']}) "
        f"b12={cov_receipt['deltas']['verify_b12_steps']}({cov_receipt['statuses']['verify_b12']}) "
        f"t6={cov_receipt['deltas']['verify_t6_steps']}({cov_receipt['statuses']['verify_t6']}) "
        f"t12={cov_receipt['deltas']['verify_t12_steps']}({cov_receipt['statuses']['verify_t12']}) "
        f"t24p={cov_receipt['deltas']['verify_t24p_steps']} "
        f"pf_attn_fp8_sp={cov_receipt['deltas']['pf_attn_fp8_sp_calls']}({cov_receipt['statuses']['pf_attn_fp8_sp']}) "
        f"two_stage_lmhead={cov_receipt['deltas']['two_stage_lmhead_calls']}({cov_receipt['statuses']['two_stage_lmhead']}) "
        f"bf16_lmhead={cov_receipt['deltas']['bf16_full_lmhead_calls']} "
        f"-> {'COVERED' if cov_receipt['passed'] else '[UNCOVERED] ' + ','.join(cov_receipt['uncovered_paths'])}",
        flush=True,
    )

    overall = ppl_res["passed"] and decode_tf_res["passed"] and long_tf_res["passed"]
    if sp_tf_res is not None:
        overall = overall and sp_tf_res["passed"]
    for bres in b6_b12_res.values():
        overall = overall and bres["passed"]
    if t12_tf_res is not None:
        overall = overall and t12_tf_res["passed"]
    if args.check_coverage:
        overall = overall and cov_receipt["passed"]

    report: dict[str, Any] = {
        "url": args.url,
        "model": model,
        "passed": overall,
        "fingerprint_4tuple": fp_4tuple,
        "path_coverage_receipt": cov_receipt,
        "ppl": ppl_res,
        "decode_tf": decode_tf_res,
        "long_tf": long_tf_res,
    }
    if sp_tf_res is not None:
        report["sp_tf"] = sp_tf_res
    if b6_b12_res:
        report["b6_b12_probe_tf"] = b6_b12_res
    if t12_tf_res is not None:
        report["t12_probe_tf"] = t12_tf_res
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"[eval_ppl_logprob] OVERALL: {'PASS' if overall else 'FAIL'}", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
