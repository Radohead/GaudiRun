#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent reference oracle for G2M-V2 `utf8_canon_sha256_b256_v2` prefix keyspace.

Zero external dependencies. Used to generate and verify cross-language golden JSON
test vectors shared by `g2m-gateway` (Rust) and `g2m_server` (C++).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import pathlib
import sys
from typing import Any

HASH_SCHEME_TOKEN_V1 = "token_splitmix64_b256_v1"
HASH_SCHEME_UTF8_CANON_V2 = "utf8_canon_sha256_b256_v2"
CANON_SPEC_VERSION_V2 = 2
CANON_BLOCK_UNITS_V2 = 1024

_REASONING_EFFORT_MAP = {
    "low": 50,
    "medium": 65,
    "high": 75,
    "xhigh": 90,
    "max": 100,
}


def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


_ASCII_WS = " \t\r\n\f"


def trim_ascii_ws(s: str) -> str:
    return s.strip(_ASCII_WS)


def strip_ascii_ws(s: str) -> str:
    return "".join(ch for ch in s if ch not in _ASCII_WS)


def format_jcs_f64(x: float) -> str:
    """Deterministic RFC-8785 (JCS / ECMAScript Number::toString) finite IEEE-754 formatter."""
    if not math.isfinite(x):
        return "null"
    if x == 0.0:
        return "0"
    neg = x < 0.0
    abs_x = -x if neg else x
    raw = repr(abs_x)
    if "e" in raw or "E" in raw:
        idx = raw.find("e") if "e" in raw else raw.find("E")
        mantissa = raw[:idx]
        exp_part = int(raw[idx + 1 :])
    else:
        mantissa = raw
        exp_part = 0
    digits_chars: list[str] = []
    frac_digits = 0
    after_dot = False
    for ch in mantissa:
        if ch == ".":
            after_dot = True
        elif "0" <= ch <= "9":
            digits_chars.append(ch)
            if after_dot:
                frac_digits += 1
    digits = "".join(digits_chars)
    lead = len(digits) - len(digits.lstrip("0"))
    if lead == len(digits):
        return "0"
    trimmed = digits[lead:]
    sig = trimmed.rstrip("0")
    trail_zeros = len(trimmed) - len(sig)
    k = len(sig)
    n = exp_part - frac_digits + trail_zeros + k

    prefix = "-" if neg else ""
    if k <= n <= 21:
        return prefix + sig + ("0" * (n - k))
    if 0 < n <= 21:
        return prefix + sig[:n] + "." + sig[n:]
    if -6 < n <= 0:
        return prefix + "0." + ("0" * (-n)) + sig
    e = n - 1
    e_str = f"+{e}" if e >= 0 else str(e)
    if k == 1:
        return f"{prefix}{sig[0]}e{e_str}"
    return f"{prefix}{sig[0]}.{sig[1:]}e{e_str}"


def canonicalize_json(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        # Match Rust `serde_json` and C++ `nlohmann::json`: integers outside signed 64-bit /
        # unsigned 64-bit bounds parse as IEEE-754 double and serialize via RFC-8785 JCS.
        if val < -(1 << 63) or val > (1 << 64) - 1:
            return format_jcs_f64(float(val))
        return str(val)
    if isinstance(val, float):
        return format_jcs_f64(val)
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, list):
        return "[" + ",".join(canonicalize_json(item) for item in val) + "]"
    if isinstance(val, dict):
        # UTF-8 byte order matches Rust `str::cmp` and C++ unsigned char lexicographical compare.
        items = sorted(val.items(), key=lambda kv: kv[0].encode("utf-8"))
        return (
            "{"
            + ",".join(
                f"{json.dumps(k, ensure_ascii=False)}:{canonicalize_json(v)}"
                for k, v in items
            )
            + "}"
        )
    return "null"


def _normalize_thinking_and_effort(body: dict[str, Any]) -> tuple[int, int]:
    """Returns `(thinking_flag, effort_byte)` aligned with g2m_server_routes.cpp.

    thinking_flag: 0 = unspecified, 1 = true, 2 = false.
    effort_byte: 1..=100, or 255 = unspecified.
    """
    has_explicit = False
    enable_thinking: bool | None = None
    if isinstance(body.get("enable_thinking"), bool):
        enable_thinking = body["enable_thinking"]
        has_explicit = True
    ctk = body.get("chat_template_kwargs")
    if enable_thinking is None and isinstance(ctk, dict):
        if isinstance(ctk.get("enable_thinking"), bool):
            enable_thinking = ctk["enable_thinking"]
            has_explicit = True
        elif isinstance(ctk.get("thinking"), bool):
            enable_thinking = ctk["thinking"]
            has_explicit = True

    effort_byte = 255
    raw_effort = body.get("reasoning_effort")
    if isinstance(raw_effort, str):
        key = trim_ascii_ws(raw_effort).lower()
        if key in _REASONING_EFFORT_MAP:
            effort_byte = _REASONING_EFFORT_MAP[key]
            if not has_explicit:
                enable_thinking = True
        elif key in ("none", "off"):
            enable_thinking = False
    elif isinstance(raw_effort, int) and not isinstance(raw_effort, bool):
        if 1 <= raw_effort <= 100:
            effort_byte = raw_effort
            if not has_explicit:
                enable_thinking = True

    thinking_flag = 0 if enable_thinking is None else (1 if enable_thinking else 2)
    return thinking_flag, effort_byte


def _normalize_tool_choice(body: dict[str, Any]) -> tuple[str, str | None, bool]:
    """Returns `(tool_choice_mode, forced_tool_name, parallel_tool_calls)`."""
    tc = body.get("tool_choice")
    mode = "auto"
    forced_name: str | None = None
    if isinstance(tc, str):
        s = trim_ascii_ws(tc).lower()
        if s in ("auto", "none", "required"):
            mode = s
    elif isinstance(tc, dict):
        t = tc.get("type")
        if t == "function" and isinstance(tc.get("function"), dict):
            name = tc["function"].get("name")
            if isinstance(name, str) and trim_ascii_ws(name):
                mode = "function"
                forced_name = trim_ascii_ws(name)
        elif isinstance(t, str) and t in ("auto", "none", "required"):
            mode = t

    parallel = body.get("parallel_tool_calls")
    # P1-12: strict JSON boolean semantics matching Rust Value::as_bool() (default True).
    parallel_bool = parallel if isinstance(parallel, bool) else True
    return mode, forced_name, parallel_bool


def _canonical_tools_hash(body: dict[str, Any], tool_choice_mode: str) -> bytes:
    """Only hashes tool definitions (NOT tail-appended tool_choice/parallel_tool_calls)."""
    if tool_choice_mode == "none":
        return bytes(32)
    tools = body.get("tools")
    if not isinstance(tools, list) or len(tools) == 0:
        return bytes(32)
    return sha256_bytes(canonicalize_json(tools).encode("utf-8"))


def _canonical_response_format_hash(body: dict[str, Any]) -> bytes:
    rf = body.get("response_format")
    if rf is None:
        return bytes(32)
    if isinstance(rf, dict) and len(rf) == 0:
        return bytes(32)
    return sha256_bytes(canonicalize_json(rf).encode("utf-8"))


def _media_salt(kind: str, uri: str) -> bytes:
    """Computes collision-safe SHA-256 media salt without placing base64 in chunk_buf."""
    trimmed = trim_ascii_ws(uri)
    if trimmed.startswith("data:"):
        comma = trimmed.find(",")
        if comma >= 0:
            meta = trimmed[5:comma].lower()
            payload = trimmed[comma + 1 :]
            if ";base64" in meta:
                compact = strip_ascii_ws(payload)
                try:
                    raw = base64.b64decode(compact, validate=True)
                    tag = b"img_b64\0" if kind == "img" else b"vid_b64\0"
                    return sha256_bytes(tag + raw)
                except Exception:
                    pass
        tag = b"img_raw\0" if kind == "img" else b"vid_raw\0"
        return sha256_bytes(tag + trimmed.encode("utf-8"))
    tag = b"img_url\0" if kind == "img" else b"vid_url\0"
    return sha256_bytes(tag + trimmed.encode("utf-8"))


def _canonicalize_tool_calls(tool_calls: Any) -> str:
    if not isinstance(tool_calls, list):
        return canonicalize_json(tool_calls)
    normalized = []
    for item in tool_calls:
        if isinstance(item, dict):
            cp = dict(item)
            fn = cp.get("function")
            if isinstance(fn, dict):
                fn_cp = dict(fn)
                args = fn_cp.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        fn_cp["arguments"] = canonicalize_json(parsed)
                    except Exception:
                        pass
                cp["function"] = fn_cp
            normalized.append(cp)
        else:
            normalized.append(item)
    return canonicalize_json(normalized)


def _extract_segments(body: dict[str, Any]) -> tuple[list[tuple[str, list[bytes]]], str, str | None, bool]:
    thinking_flag, effort_byte = _normalize_thinking_and_effort(body)
    tc_mode, forced_name, parallel_tools = _normalize_tool_choice(body)
    del thinking_flag, effort_byte

    segments: list[tuple[str, list[bytes]]] = []
    messages = body.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role") if isinstance(msg.get("role"), str) else "user"
            text_parts: list[str] = [f"role:{role}\n"]
            salts: list[bytes] = []

            name = msg.get("name")
            if isinstance(name, str) and name:
                text_parts.append(f"\x1ename:{name}\n")
            tc_id = msg.get("tool_call_id")
            if isinstance(tc_id, str) and tc_id:
                text_parts.append(f"\x1etool_call_id:{tc_id}\n")

            reasoning = msg.get("reasoning_content")
            if not isinstance(reasoning, str) or not reasoning:
                alt_r = msg.get("reasoning")
                reasoning = alt_r if isinstance(alt_r, str) else ""
            if reasoning:
                text_parts.append(f"\x1ereasoning:{reasoning}\n")

            content = msg.get("content")
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        text_parts.append(canonicalize_json(part))
                        continue
                    ptype = part.get("type") if isinstance(part.get("type"), str) else ""
                    if ptype == "text":
                        t = part.get("text")
                        if isinstance(t, str):
                            text_parts.append(t)
                    elif ptype in ("image_url", "input_image"):
                        img_obj = part.get("image_url")
                        url = img_obj.get("url") if isinstance(img_obj, dict) else img_obj
                        text_parts.append("\x1eimg\n")
                        if isinstance(url, str):
                            salts.append(_media_salt("img", url))
                    elif ptype in ("video_url", "input_video"):
                        vid_obj = part.get("video_url")
                        url = vid_obj.get("url") if isinstance(vid_obj, dict) else vid_obj
                        text_parts.append("\x1evid\n")
                        if isinstance(url, str):
                            salts.append(_media_salt("vid", url))
                    else:
                        text_parts.append(canonicalize_json(part))

            tcs = msg.get("tool_calls")
            if isinstance(tcs, list) and len(tcs) > 0:
                text_parts.append("\x1etool_calls:")
                text_parts.append(_canonicalize_tool_calls(tcs))

            segments.append(("".join(text_parts), salts))
    elif isinstance(body.get("prompt"), str):
        segments.append((body["prompt"], []))

    return segments, tc_mode, forced_name, parallel_tools


def _digest_to_u128(digest: bytes) -> int:
    return int.from_bytes(digest[:16], "big")


def _chain_hash_v2(prev: int, chunk: bytes, salts: list[bytes]) -> int:
    h = hashlib.sha256()
    h.update(b"g2m_blk_v2\0")
    h.update(prev.to_bytes(16, "big"))
    h.update(len(chunk).to_bytes(4, "big"))
    h.update(chunk)
    h.update(len(salts).to_bytes(4, "big"))
    for s in salts:
        h.update(s)
    return _digest_to_u128(h.digest())


def compute_canon_summary_v2(body: dict[str, Any]) -> tuple[int, list[int], str]:
    """Computes `(seed, blocks, tail_markers)` for cross-language differential fuzzing."""
    thinking_flag, effort_byte = _normalize_thinking_and_effort(body)
    segments, tc_mode, forced_name, parallel_tools = _extract_segments(body)
    tools_hash = _canonical_tools_hash(body, tc_mode)
    rf_hash = _canonical_response_format_hash(body)

    seed_h = hashlib.sha256()
    seed_h.update(b"g2m_canon_v2\0")
    seed_h.update(tools_hash)
    seed_h.update(bytes([thinking_flag, effort_byte]))
    seed_h.update(rf_hash)
    seed = _digest_to_u128(seed_h.digest())

    blocks: list[int] = []
    prev = seed
    chunk_buf = bytearray()
    chunk_units = 0

    for seg_text, salts in segments:
        emitted_salt = False
        raw = seg_text.encode("utf-8")
        for b in raw:
            chunk_buf.append(b)
            chunk_units += 1 + (b >> 7)
            if chunk_units >= CANON_BLOCK_UNITS_V2:
                s = [] if emitted_salt else salts
                emitted_salt = True
                prev = _chain_hash_v2(prev, bytes(chunk_buf), s)
                blocks.append(prev)
                chunk_buf.clear()
                chunk_units = 0
        s = [] if emitted_salt else salts
        prev = _chain_hash_v2(prev, bytes(chunk_buf), s)
        blocks.append(prev)
        chunk_buf.clear()
        chunk_units = 0

    if not blocks:
        blocks.append(seed)

    # Append tail-only tool_choice / parallel_tool_calls markers AFTER the final message anchor
    # so changing tool_choice from "auto" to "required" preserves all cached prefix blocks.
    tail_markers: list[str] = []
    if tc_mode == "required":
        tail_markers.append("\x1etc:required")
    elif tc_mode == "function" and forced_name:
        tail_markers.append(f"\x1etc:function:{forced_name}")
    if not parallel_tools and tc_mode != "none":
        tail_markers.append("\x1eptc:false")
    tail_str = "".join(tail_markers)
    if tail_str:
        tail_bytes = tail_str.encode("utf-8")
        prev = _chain_hash_v2(prev, tail_bytes, [])
        blocks.append(prev)

    return seed, blocks, tail_str


def compute_canon_blocks_v2(body: dict[str, Any]) -> list[int]:
    """Computes raw canonical `utf8_canon_sha256_b256_v2` block hashes (model-alias & tenant agnostic)."""
    _, blocks, _ = compute_canon_summary_v2(body)
    return blocks


def apply_radix_tenant_domain_v2(key: int, sanitized_tenant: str) -> int:
    if not sanitized_tenant:
        return key
    h = hashlib.sha256()
    h.update(b"g2m_radix_tenant_v2\0")
    h.update(sanitized_tenant.encode("utf-8"))
    h.update(b"\0")
    h.update(key.to_bytes(16, "big"))
    return _digest_to_u128(h.digest())


def build_bloom_sha256_double_hash(keys: list[int], num_bits: int, num_hashes: int) -> str:
    bits = bytearray((num_bits + 7) // 8)
    for key in keys:
        d = hashlib.sha256(key.to_bytes(16, "big")).digest()
        h1 = int.from_bytes(d[0:8], "big")
        h2 = int.from_bytes(d[8:16], "big") | 1
        for i in range(num_hashes):
            bit = (h1 + i * h2) % num_bits
            bits[bit // 8] |= 1 << (bit % 8)
    return base64.b64encode(bytes(bits)).decode("ascii")


def hex32(val: int) -> str:
    return f"{val:032x}"


def build_fixture() -> dict[str, Any]:
    tools_a = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a UTF-8 source file slice from the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_code",
                "description": "Search symbols across repository files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "glob": {"type": "string"},
                    },
                    "required": ["query"],
                },
            },
        },
    ]
    # Exact semantic equivalent of tools_a with permuted object keys
    tools_a_reordered = [
        {
            "function": {
                "parameters": {
                    "required": ["path"],
                    "properties": {
                        "end_line": {"type": "integer"},
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                    },
                    "type": "object",
                },
                "description": "Read a UTF-8 source file slice from the workspace.",
                "name": "read_file",
            },
            "type": "function",
        },
        {
            "function": {
                "name": "search_code",
                "parameters": {
                    "properties": {
                        "glob": {"type": "string"},
                        "query": {"type": "string"},
                    },
                    "required": ["query"],
                    "type": "object",
                },
                "description": "Search symbols across repository files.",
            },
            "type": "function",
        },
    ]

    sys_prompt = (
        "You are a systems architect reviewing a heterogeneous inference router. "
        "Preserve strict fail-closed invariants, verify cross-layer contracts with "
        "non-synthetic payloads, and cite exact source locations before recommending changes. "
    ) * 12

    turn1_openai = {
        "model": "deepseek-auto",
        "enable_thinking": True,
        "reasoning_effort": "high",
        "tools": tools_a,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": "Audit /v1/radix_digest keyspace alignment between gateway and engine. 中文多字节边界检查。",
            },
        ],
    }

    turn2_openai = {
        "model": "deepseek-v4.1-flash-g2m-8c",
        "enable_thinking": True,
        "reasoning_effort": "high",
        "tools": tools_a_reordered,
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": "Audit /v1/radix_digest keyspace alignment between gateway and engine. 中文多字节边界检查。",
            },
            {
                "role": "assistant",
                "reasoning_content": "Let me inspect the digest exporter and parser.",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_01",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"start_line":1,"path":"src/prefix_index.rs"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_01",
                "content": "pub const HASH_SCHEME_UTF8_CANON_V2: &str = \"utf8_canon_sha256_b256_v2\";",
            },
            {
                "role": "user",
                "content": "Summarize the root cause and propose v2 fail-closed validation.",
            },
        ],
    }

    turn2_tool_choice_none = {
        "model": "deepseek-auto",
        "enable_thinking": True,
        "reasoning_effort": "high",
        "tools": tools_a,
        "tool_choice": "none",
        "messages": turn1_openai["messages"],
    }

    # Tiny 1x1 PNG bytes (valid base64) for multimodal parity tests
    png_b64_compact = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    png_b64_wrapped = png_b64_compact[:32] + "\n  " + png_b64_compact[32:]
    png_b64_alt = base64.b64encode(b"\x89PNG\r\n\x1a\nDIFFERENT_IMAGE_BYTES_123456").decode("ascii")

    mm_openai_compact = {
        "model": "deepseek-auto",
        "messages": [
            {"role": "system", "content": "Inspect screenshots concisely."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare this architecture diagram."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{png_b64_compact}"},
                    },
                ],
            },
        ],
    }
    mm_openai_wrapped = {
        "model": "mistral5",
        "messages": [
            {"role": "system", "content": "Inspect screenshots concisely."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare this architecture diagram."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{png_b64_wrapped}"},
                    },
                ],
            },
        ],
    }
    mm_openai_alt = {
        "model": "deepseek-auto",
        "messages": [
            {"role": "system", "content": "Inspect screenshots concisely."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare this architecture diagram."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{png_b64_alt}"},
                    },
                ],
            },
        ],
    }

    anthropic_mm_equiv = {
        "model": "deepseek-auto",
        "max_tokens": 256,
        "system": [{"type": "text", "text": "Inspect screenshots concisely."}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare this architecture diagram."},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": png_b64_compact,
                        },
                    },
                ],
            }
        ],
    }

    anthropic_multiturn = {
        "model": "deepseek-auto",
        "max_tokens": 16384,
        "system": [{"type": "text", "text": sys_prompt}],
        "thinking": {"type": "enabled", "budget_tokens": 12000},
        "tools": [
            {
                "name": "read_file",
                "description": "Read a UTF-8 source file slice from the workspace.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
            {
                "name": "search_code",
                "description": "Search symbols across repository files.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "glob": {"type": "string"},
                    },
                    "required": ["query"],
                },
            },
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Audit /v1/radix_digest keyspace alignment between gateway and engine. 中文多字节边界检查。",
                    }
                ],
            }
        ],
    }

    # Long prefix spec (reconstructed deterministically in both Python and Rust so fixture stays compact)
    long_91k_unit = "fn verify_radix_keyspace_block(idx: u64) -> u64 { idx.wrapping_mul(0x9e3779b9) }\n"
    long_91k_sys = long_91k_unit * 4800  # ~369 KB (~92K equiv tokens at 4B/tok)
    long_91k_turn1 = {
        "model": "deepseek-auto",
        "messages": [
            {"role": "system", "content": long_91k_sys},
            {"role": "user", "content": "Locate the mismatch in export_radix_digest."},
        ],
    }
    long_91k_turn1_blocks = compute_canon_blocks_v2(long_91k_turn1)

    # P1-12: Scientific-notation floats, -0.0, integer-valued floats, and nested tool_calls float args
    float_tools_req = {
        "model": "deepseek-auto",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "optimize_grid",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "eps": {"type": "number", "multipleOf": 1e-6, "minimum": -0.0, "default": 1e-5},
                            "tiny": {"type": "number", "minimum": 1e-7, "exclusiveMinimum": 5e-324},
                            "huge": {"type": "number", "maximum": 1e20, "exclusiveMaximum": 1e21},
                            "unit": {"type": "number", "const": 1.0},
                        },
                    },
                },
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "grid", "schema": {"minimum": -1.5e-6, "maximum": 1.5e20}},
        },
        "messages": [
            {"role": "system", "content": "Evaluate numeric grid tolerances."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_f1",
                        "type": "function",
                        "function": {
                            "name": "optimize_grid",
                            "arguments": '{"z": 1e-6, "a": 1e20, "neg0": -0.0, "small": 1e-5}',
                        },
                    }
                ],
            },
            {"role": "user", "content": "Confirm JCS float parity across Rust and C++."},
        ],
    }
    float_tools_blocks = compute_canon_blocks_v2(float_tools_req)

    # P1-12: ASCII-only whitespace trimming (\v & Unicode NBSP preserved) + strict bool parallel_tool_calls
    ws_nonbool_req = {
        "model": "deepseek-auto",
        "parallel_tool_calls": 0,  # non-bool MUST default to true (no tail \x1eptc:false)
        "tools": tools_a,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect whitespace edge cases."},
                    {"type": "image_url", "image_url": {"url": "\x0bhttps://example.com/vtab.png"}},
                    {"type": "image_url", "image_url": {"url": "\u00a0https://example.com/nbsp.png"}},
                    {"type": "image_url", "image_url": {"url": " \t\r\n\fhttps://example.com/ascii.png\n"}},
                ],
            }
        ],
    }
    ws_nonbool_blocks = compute_canon_blocks_v2(ws_nonbool_req)

    # P1-13: Large CJK prompt exceeding legacy 4096 canon block cap (~4,600 blocks)
    cjk_unit = "中文长上下文前缀缓存对齐验证测试数据块。"  # 20 chars = 60 UTF-8 bytes = 120 units
    cjk_repeat = 39000  # 4,680,000 units -> ~4,570 blocks (> 4096 legacy cap!)
    cjk_long_req = {
        "model": "deepseek-auto",
        "messages": [
            {"role": "system", "content": cjk_unit * cjk_repeat},
            {"role": "user", "content": "确认尾部块未被4096上限截断。"},
        ],
    }
    cjk_long_blocks = compute_canon_blocks_v2(cjk_long_req)
    assert len(cjk_long_blocks) > 4500, f"expected >4500 CJK blocks, got {len(cjk_long_blocks)}"

    t1_blocks = compute_canon_blocks_v2(turn1_openai)
    t2_blocks = compute_canon_blocks_v2(turn2_openai)
    t_none_blocks = compute_canon_blocks_v2(turn2_tool_choice_none)
    mm_compact_blocks = compute_canon_blocks_v2(mm_openai_compact)
    mm_wrapped_blocks = compute_canon_blocks_v2(mm_openai_wrapped)
    mm_alt_blocks = compute_canon_blocks_v2(mm_openai_alt)

    assert t2_blocks[: len(t1_blocks)] == t1_blocks, "Turn 2 must preserve Turn 1 canonical blocks"
    assert len(t2_blocks) > len(t1_blocks) + 1, "Turn 2 adds assistant/tool/user + tail constraint blocks"
    assert t_none_blocks[0] != t1_blocks[0], "tool_choice=none must diverge at seed block 0"
    assert mm_compact_blocks == mm_wrapped_blocks, "Whitespace-wrapped base64 and model alias must match"
    assert mm_compact_blocks != mm_alt_blocks, "Different image payload must diverge"

    alpha_t1 = [apply_radix_tenant_domain_v2(k, "tenant-alpha") for k in t1_blocks]
    beta_t1 = [apply_radix_tenant_domain_v2(k, "tenant-beta") for k in t1_blocks]
    assert set(alpha_t1).isdisjoint(set(beta_t1))

    return {
        "fixture_version": 2,
        "hash_scheme": HASH_SCHEME_UTF8_CANON_V2,
        "canon_spec_version": CANON_SPEC_VERSION_V2,
        "canon_block_units": CANON_BLOCK_UNITS_V2,
        "cases": {
            "openai_turn1": {
                "request": turn1_openai,
                "expected_blocks": [hex32(k) for k in t1_blocks],
                "expected_tenant_alpha": [hex32(k) for k in alpha_t1],
                "expected_tenant_beta": [hex32(k) for k in beta_t1],
                "expected_bloom_512_h4": build_bloom_sha256_double_hash(t1_blocks, 512, 4),
            },
            "openai_turn2_reordered_tools_required": {
                "request": turn2_openai,
                "expected_blocks": [hex32(k) for k in t2_blocks],
                "shared_prefix_len": len(t1_blocks),
            },
            "openai_turn1_tool_choice_none": {
                "request": turn2_tool_choice_none,
                "expected_blocks": [hex32(k) for k in t_none_blocks],
            },
            "anthropic_turn1_equivalent": {
                "request": anthropic_multiturn,
                "expected_blocks": [hex32(k) for k in t1_blocks],
            },
            "multimodal_openai_compact": {
                "request": mm_openai_compact,
                "expected_blocks": [hex32(k) for k in mm_compact_blocks],
            },
            "multimodal_openai_wrapped_alias": {
                "request": mm_openai_wrapped,
                "expected_blocks": [hex32(k) for k in mm_wrapped_blocks],
            },
            "multimodal_openai_different_image": {
                "request": mm_openai_alt,
                "expected_blocks": [hex32(k) for k in mm_alt_blocks],
            },
            "multimodal_anthropic_equivalent": {
                "request": anthropic_mm_equiv,
                "expected_blocks": [hex32(k) for k in mm_compact_blocks],
            },
            "long_91k_equiv": {
                "system_unit": long_91k_unit,
                "system_repeat": 4800,
                "user_turn1": "Locate the mismatch in export_radix_digest.",
                "expected_block_count": len(long_91k_turn1_blocks),
                "expected_head_block": hex32(long_91k_turn1_blocks[0]),
                "expected_mid_block_index": 180,
                "expected_mid_block": hex32(long_91k_turn1_blocks[180]),
                "expected_tail_block": hex32(long_91k_turn1_blocks[-1]),
            },
            "p1_12_scientific_floats_and_neg_zero": {
                "request": float_tools_req,
                "expected_blocks": [hex32(k) for k in float_tools_blocks],
            },
            "p1_12_ws_vtab_nbsp_and_nonbool_ptc": {
                "request": ws_nonbool_req,
                "expected_blocks": [hex32(k) for k in ws_nonbool_blocks],
            },
            "p1_13_cjk_over_4096_blocks": {
                "system_unit": cjk_unit,
                "system_repeat": cjk_repeat,
                "user_turn1": "确认尾部块未被4096上限截断。",
                "expected_block_count": len(cjk_long_blocks),
                "expected_head_block": hex32(cjk_long_blocks[0]),
                "expected_block_4095": hex32(cjk_long_blocks[4095]),
                "expected_block_4096": hex32(cjk_long_blocks[4096]),
                "expected_tail_block": hex32(cjk_long_blocks[-1]),
            },
        },
        "legacy_v1_mismatch_payloads": {
            "implicit_v1_no_scheme": {
                "schema_version": 1,
                "block_tokens": 256,
                "epoch": 77,
                "total_cached_blocks": 2,
                "prefix_hashes": [
                    "0123456789abcdeffedcba9876543210",
                    "deadbeefcafebabe0123456789abcdef",
                ],
            },
            "explicit_v1_token_splitmix64": {
                "schema_version": 2,
                "hash_scheme": HASH_SCHEME_TOKEN_V1,
                "block_tokens": 256,
                "epoch": 88,
                "total_cached_blocks": 1,
                "prefix_hashes": ["0123456789abcdeffedcba9876543210"],
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify G2M-V2 canonical prefix vectors")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent.parent
        / "tests"
        / "fixtures"
        / "radix_canon_v2_vectors.json",
    )
    parser.add_argument("--verify", action="store_true", help="Verify existing fixture matches oracle")
    args = parser.parse_args()

    expected = build_fixture()
    rendered = json.dumps(expected, indent=2, ensure_ascii=False) + "\n"
    if args.verify:
        if not args.output.is_file():
            sys.stderr.write(f"MISSING fixture: {args.output}\n")
            return 1
        actual = args.output.read_text(encoding="utf-8")
        if actual != rendered:
            sys.stderr.write(f"FIXTURE DRIFT detected at {args.output}\n")
            return 1
        print(f"ORACLE VERIFY PASSED: {args.output} matches utf8_canon_sha256_b256_v2 oracle.")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"WROTE fixture: {args.output} ({len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
