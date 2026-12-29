#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Automated Rust <-> C++ differential fuzzer for G2M-V2 `utf8_canon_sha256_b256_v2`.

Generates >= 200 diverse deterministic OpenAI Chat/Completions JSON requests covering:
  - Scientific-notation & boundary IEEE-754 floats (1e-6, 1e-5, 1e-7, 1e20, 1e21, -0.0,
    1.0, subnormals, random floats) in `tools`, `response_format`, and `tool_calls.arguments`
  - Large CJK / mixed-UTF8 prompts producing > 4,500 canonical blocks (verifies P1-13)
  - 10K-token `tools` schemas + short messages
  - Multimodal `image_url` / `input_image` / `video_url` / `input_video` with compact &
    whitespace-wrapped base64, malformed base64, ASCII ws (` \\t\\r\\n\\f`), vertical tab
    (`\\v`), and Unicode whitespace (`\\u00a0`, `\\u3000`)
  - Non-boolean `parallel_tool_calls` (`0`, `""`, `[]`, `"false"`), `tool_choice` variants,
    `reasoning_effort` strings/ints, `chat_template_kwargs`, `reasoning_content` / `reasoning`

Compares Rust (`canon_v2_cli`) and C++ (`g2m_canon_v2_cli`) byte-for-byte on:
  `seed`, `block_count`, EVERY `blocks[i]` hex32 hash, and `tail_markers`.

Also includes `--prove-red` fault-injection self-verification proving the comparator catches
legacy `1e-06` float drift, `4096`-block truncation, and `\\v` whitespace drift.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import subprocess
import sys
from typing import Any

EDGE_FLOATS: list[float] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.125,
    1e-5,
    -1e-5,
    1e-6,
    -1e-6,
    1.5e-6,
    9.99999e-7,
    1e-7,
    -1e-7,
    1e-20,
    1e19,
    1e20,
    -1e20,
    1e21,
    -1e21,
    1.25e25,
    123456.7890123,
    5e-324,
    2.2250738585072014e-308,
    1.7976931348623157e308,
]

CJK_FRAGMENTS = [
    "前缀缓存键域跨语言一致校验。",
    "异构推理集群路由与并发防漂移测试，包含中文标点与数字12345。",
    "混合专家模型量化精度治理：零容忍静默失配！",
    "🚀多字节Emoji与UTF-8边界测试αβγδε。",
]

ASCII_FRAGMENTS = [
    "fn route_request(seed: u128, blk: usize) -> u64 { seed as u64 ^ (blk as u64) }\n",
    "SELECT tenant_id, count(*) FROM radix_slots WHERE epoch >= 42 GROUP BY 1;\n",
    "Analyze latency distribution across C32/C64/C128 under 1M context.\n",
    "edge\twhitespace\r\n\f and \x0b vertical-tab plus \u00a0 nbsp \u3000 ideographic.",
]


def _rand_float(rng: random.Random) -> float:
    if rng.random() < 0.65:
        return rng.choice(EDGE_FLOATS)
    mant = rng.uniform(-9.999999, 9.999999)
    exp = rng.choice([-300, -25, -8, -7, -6, -5, -4, -1, 0, 1, 5, 19, 20, 21, 22, 100])
    val = mant * (10.0**exp)
    if val == 0.0 and rng.random() < 0.5:
        return -0.0
    return val


def _rand_schema_obj(rng: random.Random, depth: int = 0) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    keys = ["z_eps", "a_max", "m_step", "中文键", "k_neg0", "b_flag", "nested"]
    rng.shuffle(keys)
    for k in keys[: rng.randint(2, len(keys))]:
        r = rng.random()
        if r < 0.45:
            obj[k] = _rand_float(rng)
        elif r < 0.60:
            obj[k] = rng.randint(-10**12, 10**12)
        elif r < 0.72:
            obj[k] = rng.choice([True, False, None])
        elif r < 0.85:
            obj[k] = rng.choice(["number", "string", "a\"b\\c\n\t\x0b"])
        elif depth < 2:
            obj[k] = _rand_schema_obj(rng, depth + 1)
        else:
            obj[k] = [_rand_float(rng), _rand_float(rng)]
    return obj


def _rand_media_url(rng: random.Random, is_video: bool) -> str:
    kind_r = rng.random()
    ws_pre = rng.choice(["", " ", " \t\r\n\f", "\x0b", "\u00a0", "\u3000", " \x0b"])
    ws_post = rng.choice(["", " ", "\n\f", "\x0b", "\u00a0"])
    if kind_r < 0.45:
        raw = rng.randbytes(rng.randint(8, 96))
        b64 = base64.b64encode(raw).decode("ascii")
        if rng.random() < 0.5 and len(b64) > 12:
            b64 = b64[:10] + " \n\t\r\f" + b64[10:]
        mime = "video/mp4" if is_video else "image/png"
        return f"{ws_pre}data:{mime};BASE64,{b64}{ws_post}"
    if kind_r < 0.65:
        # Malformed base64 or raw data URI (tests raw fallback parity)
        return f"{ws_pre}data:image/png;base64,NOT_VALID_B64!!@@\x0b{rng.randint(1, 999)}{ws_post}"
    ext = "mp4" if is_video else "png"
    return f"{ws_pre}https://cdn.example.invalid/media/{rng.randint(1, 99999)}.{ext}{ws_post}"


def _rand_text(rng: random.Random, min_frags: int = 1, max_frags: int = 12) -> str:
    parts = []
    for _ in range(rng.randint(min_frags, max_frags)):
        if rng.random() < 0.5:
            parts.append(rng.choice(CJK_FRAGMENTS))
        else:
            parts.append(rng.choice(ASCII_FRAGMENTS))
    return "".join(parts)


def generate_corpus(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    corpus: list[dict[str, Any]] = []

    # Case 0: Targeted P1-12 float minefield (1e-6, 1e-5, 1e-7, 1e20, 1e21, -0.0, 1.0, subnormal)
    corpus.append(
        {
            "model": "deepseek-auto",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "float_minefield",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                f"f_{i}": {"const": v} for i, v in enumerate(EDGE_FLOATS)
                            },
                        },
                    },
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": {"vals": EDGE_FLOATS}},
            },
            "messages": [
                {"role": "system", "content": "Float parity gate."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {
                                "name": "float_minefield",
                                "arguments": '{"b":1e-6,"a":1e20,"c":-0.0,"d":1e-5,"e":1e21,"f":1e-7}',
                            },
                        }
                    ],
                },
                {"role": "user", "content": "Verify."},
            ],
        }
    )

    # Case 1: Targeted P1-12 whitespace (\v, NBSP, ideographic space) & non-bool parallel_tool_calls
    corpus.append(
        {
            "model": "deepseek-auto",
            "parallel_tool_calls": 0,
            "tool_choice": " \trequired\r\n",
            "reasoning_effort": " \x0bhigh",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Whitespace and bool coercion check."},
                        {"type": "image_url", "image_url": {"url": "\x0bhttps://example.invalid/v.png"}},
                        {"type": "image_url", "image_url": {"url": "\u00a0https://example.invalid/u.png"}},
                        {"type": "video_url", "video_url": {"url": " \t\fhttps://example.invalid/a.mp4\r\n"}},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD\x0bRA=="}},
                    ],
                }
            ],
        }
    )

    # Case 2: Targeted P1-13 large CJK (> 4,500 canonical blocks, exceeds legacy 4096 cap!)
    corpus.append(
        {
            "model": "deepseek-auto",
            "messages": [
                {"role": "system", "content": "中文前缀缓存超长测试块。" * 66000},
                {"role": "user", "content": "确认超过4096块后仍零失配。"},
            ],
            "tool_choice": "required",
            "parallel_tool_calls": False,
        }
    )

    # Case 3: Targeted P1-14 large 10K-token tools definition + short messages
    corpus.append(
        {
            "model": "deepseek-auto",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": f"tool_fn_{ti:03d}",
                        "description": f"Synthetic tool #{ti} with numeric constraints and detailed docs.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "tol": {"type": "number", "multipleOf": 1e-6, "maximum": 1e20},
                                "arg": {"type": "string", "description": "x" * 160},
                            },
                        },
                    },
                }
                for ti in range(96)
            ],
            "messages": [
                {"role": "user", "content": "Short question after huge tools schema. " * 40},
            ],
        }
    )

    # Case 4: Adversarial non-object elements in `messages` & `content` arrays (Rust/C++/Python parity)
    corpus.append(
        {
            "model": "deepseek-auto",
            "messages": [
                123,
                None,
                "str",
                {
                    "role": "user",
                    "content": [123, "abc", None, True, {"type": "text", "text": "ok"}],
                },
            ],
        }
    )

    # Case 5: Adversarial 64-bit integer boundaries, >u64/i64 overflow, control chars, Unicode keys & edge base64
    corpus.append(
        {
            "model": "deepseek-auto",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "edge_int_ctrl_unicode",
                        "parameters": {
                            "u64max": 18446744073709551615,
                            "i64min": -9223372036854775808,
                            "i64max": 9223372036854775807,
                            "p53p1": 9007199254740993,
                            "over_u64": 18446744073709551616,
                            "under_i64": -9223372036854775809,
                            "ctrl": "\x00\x01\x08\x0b\x0c\x1f\x7f\u2028\u2029🚀中文",
                            "\uffff": 1,
                            "\U00010000": 2,
                            "\u0080": 3,
                            "\u0800": 4,
                        },
                    },
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QU=="}},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QU== \n "}},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QU==AAAA"}},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QU=A"}},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QU\x0b=="}},
                        {"type": "image_url", "image_url": {"url": 123}},
                        {"type": "image_url"},
                    ],
                }
            ],
        }
    )

    # Remaining randomized cases up to `count`
    while len(corpus) < count:
        idx = len(corpus)
        req: dict[str, Any] = {
            "model": rng.choice(["deepseek-auto", "deepseek-v4.1-flash", "mistral5", "alias-x"]),
        }
        # Thinking & reasoning_effort combinations
        tk_mode = rng.randint(0, 5)
        if tk_mode == 1:
            req["enable_thinking"] = rng.choice([True, False])
        elif tk_mode == 2:
            req["chat_template_kwargs"] = {"enable_thinking": rng.choice([True, False])}
        elif tk_mode == 3:
            req["chat_template_kwargs"] = {"thinking": rng.choice([True, False])}
        if rng.random() < 0.6:
            req["reasoning_effort"] = rng.choice(
                ["low", " MEDIUM ", "\thigh\n", "xhigh", "max", "none", "off", "\x0bhigh", 1, 50, 100, 0, 101, True]
            )

        # Tools & tool_choice & parallel_tool_calls
        if rng.random() < 0.65:
            n_tools = rng.randint(0, 4)
            req["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": f"fn_{rng.randint(0, 9)}",
                        "description": _rand_text(rng, 1, 2),
                        "parameters": _rand_schema_obj(rng, 0),
                    },
                }
                for _ in range(n_tools)
            ]
        if rng.random() < 0.7:
            tc_kind = rng.randint(0, 6)
            if tc_kind == 0:
                req["tool_choice"] = rng.choice(["auto", "none", "required", " REQUIRED ", " None\n"])
            elif tc_kind == 1:
                req["tool_choice"] = {"type": "function", "function": {"name": f"  fn_{rng.randint(0, 5)} \t"}}
            elif tc_kind == 2:
                req["tool_choice"] = {"type": rng.choice(["auto", "none", "required"])}
            elif tc_kind == 3:
                req["tool_choice"] = {"type": "function", "function": {"name": "\x0bfn_vtab"}}
            else:
                req["tool_choice"] = "auto"
        if rng.random() < 0.7:
            req["parallel_tool_calls"] = rng.choice([True, False, None, 0, 1, "", "false", [], {}])

        if rng.random() < 0.45:
            req["response_format"] = rng.choice([None, {}, _rand_schema_obj(rng, 0)])

        # Completions vs Chat
        if idx % 13 == 0:
            req["prompt"] = _rand_text(rng, 0, 20)
        else:
            n_msgs = rng.randint(0, 6)
            msgs: list[dict[str, Any]] = []
            for mi in range(n_msgs):
                role = rng.choice(["system", "user", "assistant", "tool", "developer"])
                m: dict[str, Any] = {"role": role}
                if rng.random() < 0.25:
                    m["name"] = rng.choice(["", "agent_a", "tool_x"])
                if role == "tool" or rng.random() < 0.15:
                    m["tool_call_id"] = f"call_{rng.randint(0, 9)}"
                if role == "assistant" and rng.random() < 0.4:
                    key = rng.choice(["reasoning_content", "reasoning"])
                    m[key] = _rand_text(rng, 1, 3)
                c_kind = rng.randint(0, 3)
                if c_kind == 0:
                    m["content"] = _rand_text(rng, 1, 14)
                elif c_kind == 1:
                    parts: list[Any] = []
                    for _ in range(rng.randint(1, 5)):
                        pk = rng.randint(0, 5)
                        if pk <= 1:
                            parts.append({"type": "text", "text": _rand_text(rng, 1, 5)})
                        elif pk == 2:
                            url = _rand_media_url(rng, False)
                            if rng.random() < 0.7:
                                parts.append({"type": "image_url", "image_url": {"url": url}})
                            else:
                                parts.append({"type": "input_image", "image_url": url})
                        elif pk == 3:
                            url = _rand_media_url(rng, True)
                            if rng.random() < 0.7:
                                parts.append({"type": "video_url", "video_url": {"url": url}})
                            else:
                                parts.append({"type": "input_video", "video_url": url})
                        else:
                            parts.append({"type": "custom_meta", "val": _rand_float(rng), "tag": "x"})
                    m["content"] = parts
                elif c_kind == 2:
                    m["content"] = None
                else:
                    m["content"] = ""
                if role == "assistant" and rng.random() < 0.45:
                    arg_obj = _rand_schema_obj(rng, 0)
                    raw_args = (
                        json.dumps(arg_obj, ensure_ascii=False)
                        if rng.random() < 0.8
                        else "{not-valid-json"
                    )
                    m["tool_calls"] = [
                        {
                            "id": f"call_{mi}",
                            "type": "function",
                            "function": {
                                "name": f"fn_{rng.randint(0, 5)}",
                                "arguments": raw_args,
                            },
                        }
                    ]
                msgs.append(m)
            req["messages"] = msgs
        corpus.append(req)

    return corpus


def run_cli(cmd: list[str], payload_bytes: bytes) -> list[dict[str, Any]]:
    proc = subprocess.run(cmd, input=payload_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI {cmd} failed (rc={proc.returncode}): {proc.stderr.decode('utf-8', 'replace')}"
        )
    out: list[dict[str, Any]] = []
    for line in proc.stdout.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def compare_streams(
    lhs_name: str,
    lhs: list[dict[str, Any]],
    rhs_name: str,
    rhs: list[dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    if len(lhs) != len(rhs):
        errors.append(f"count mismatch: {lhs_name}={len(lhs)} vs {rhs_name}={len(rhs)}")
        return errors
    for i, (a, b) in enumerate(zip(lhs, rhs)):
        if a["seed"] != b["seed"]:
            errors.append(f"case#{i} seed mismatch: {lhs_name}={a['seed']} vs {rhs_name}={b['seed']}")
            continue
        if a["block_count"] != b["block_count"] or len(a["blocks"]) != len(b["blocks"]):
            errors.append(
                f"case#{i} block_count mismatch: {lhs_name}={a['block_count']} vs {rhs_name}={b['block_count']}"
            )
            continue
        if a["tail_markers"] != b["tail_markers"]:
            errors.append(
                f"case#{i} tail_markers mismatch: {lhs_name}={a['tail_markers']!r} vs {rhs_name}={b['tail_markers']!r}"
            )
            continue
        for bi, (ha, hb) in enumerate(zip(a["blocks"], b["blocks"])):
            if ha != hb:
                errors.append(f"case#{i} block[{bi}] mismatch: {lhs_name}={ha} vs {rhs_name}={hb}")
                break
    return errors


def prove_red_fault_injection(rust_out: list[dict[str, Any]], cpp_out: list[dict[str, Any]]) -> None:
    """Proves comparator reliably catches 1e-6 float drift, >4096 truncation, and \\v drift."""
    # 1. Simulate legacy 1e-06 vs 1e-6 seed divergence on case#0
    bad_float = [dict(r) for r in cpp_out]
    bad_float[0] = dict(bad_float[0])
    bad_float[0]["seed"] = "0" * 32
    errs_float = compare_streams("rust", rust_out, "cpp_injected_float_drift", bad_float)
    assert errs_float and "case#0 seed mismatch" in errs_float[0], f"missed float drift: {errs_float}"

    # 2. Simulate legacy kMaxCanonBindingsPerReq=4096 truncation on case#2
    bad_trunc = [dict(r) for r in cpp_out]
    bad_trunc[2] = dict(bad_trunc[2])
    bad_trunc[2]["blocks"] = bad_trunc[2]["blocks"][:4096]
    bad_trunc[2]["block_count"] = 4096
    errs_trunc = compare_streams("rust", rust_out, "cpp_injected_4096_trunc", bad_trunc)
    assert errs_trunc and "case#2 block_count mismatch" in errs_trunc[0], f"missed 4096 trunc: {errs_trunc}"

    # 3. Simulate legacy \v trim divergence on case#1
    bad_vtab = [dict(r) for r in cpp_out]
    bad_vtab[1] = dict(bad_vtab[1])
    bad_vtab[1]["blocks"] = list(bad_vtab[1]["blocks"])
    bad_vtab[1]["blocks"][0] = "f" * 32
    errs_vtab = compare_streams("rust", rust_out, "cpp_injected_vtab_drift", bad_vtab)
    assert errs_vtab and "case#1 block[0] mismatch" in errs_vtab[0], f"missed vtab drift: {errs_vtab}"
    print("[PROVE-RED] Fault-injection check PASS (caught 1e-6 float, >4096 trunc, and \\v drift)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated Rust <-> C++ differential fuzzer for canon v2")
    ap.add_argument("--rust-bin", required=True, help="Path to Rust canon_v2_cli binary")
    ap.add_argument("--cpp-bin", required=True, help="Path to C++ g2m_canon_v2_cli binary")
    ap.add_argument("--count", type=int, default=250, help="Number of diverse OpenAI requests (>=200)")
    ap.add_argument("--seed", type=int, default=20261226, help="Deterministic PRNG seed")
    ap.add_argument("--prove-red", action="store_true", help="Run fault-injection prove-red self-check")
    args = ap.parse_args()

    if args.count < 200:
        sys.stderr.write(f"ERROR: --count must be >= 200 (got {args.count})\n")
        return 2

    corpus = generate_corpus(args.count, args.seed)
    jsonl = "".join(json.dumps(req, ensure_ascii=False) + "\n" for req in corpus).encode("utf-8")

    rust_out = run_cli([args.rust_bin], jsonl)
    cpp_out = run_cli([args.cpp_bin], jsonl)

    if args.prove_red:
        prove_red_fault_injection(rust_out, cpp_out)

    errs = compare_streams("rust", rust_out, "cpp", cpp_out)
    total_blocks = sum(r["block_count"] for r in rust_out)
    max_blocks = max(r["block_count"] for r in rust_out)
    if errs:
        for e in errs[:20]:
            print(f"MISMATCH: {e}", file=sys.stderr)
        print(
            f"[FAIL] Rust <-> C++ differential fuzz: {len(errs)}/{len(corpus)} mismatched "
            f"(seed={args.seed})",
            file=sys.stderr,
        )
        return 1

    print(
        f"[PASS] Rust <-> C++ differential fuzz: 0/{len(corpus)} mismatches "
        f"(total_blocks={total_blocks}, max_blocks_single_req={max_blocks}, seed={args.seed})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
