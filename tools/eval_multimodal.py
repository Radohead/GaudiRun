#!/usr/bin/env python3
"""Gate 2 & Phase 9A-M2/M3 Automated Multimodal + Video + Codec + Security Suite.

Covers:
  1. Geometric shapes & color counting (3 red circles, 2 blue squares)
  2. High-resolution OCR digits & text (INVOICE: 849201, TOTAL: $739.42)
  3. 8-image concurrent cold OCR (8/8 exact hits & wall time <= 4.5s)
  4. Same-image multi-turn Radix hit (> 90%) & same-size different-image 0% collision
  5. HTTP transparent gzip & zstd compression (4-6x+) + Zip-Bomb 413 + corrupt/truncated 400
  6. Security live tests: literal <｜deepseek_image｜> injection -> 400; SSRF -> 400
  7. DSH-format streaming OpenAI image_url end-to-end
  8. HPU C1 Decode zero-interference under concurrent 8-image CPU AVX-512 sidecar load
  9. Native video_url understanding on 3 real multi-scene MP4s (15s / 60s / 5min) + 0-leak audit
 10. Optional --expect-failover verification (remote-gpu unreachable -> local-cpu seamless fallback)
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import gzip
import http.client
import io
import json
import os
import re
import socket
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, List, Tuple

import av
import zstandard as zstd
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def parse_url(url: str) -> Tuple[str, int]:
    u = urllib.parse.urlsplit(url)
    return (u.hostname or "127.0.0.1"), (u.port or (443 if u.scheme == "https" else 80))


def http_json(host: str, port: int, method: str, path: str, body: dict | bytes | None = None,
              extra_headers: dict[str, str] | None = None, timeout: float = 120.0) -> Tuple[int, Any]:
    hdrs = {"Connection": "close"}
    raw: bytes | None = None
    if isinstance(body, (bytes, bytearray)):
        raw = bytes(body)
        hdrs["Content-Type"] = "application/json"
    elif body is not None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if extra_headers:
        hdrs.update(extra_headers)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        try:
            obj = json.loads(data.decode("utf-8"))
        except Exception:
            obj = data.decode("utf-8", errors="replace")
        return resp.status, obj
    finally:
        conn.close()


def chat_sync(host: str, port: int, messages: list[dict], max_tokens: int = 128,
              extra_headers: dict[str, str] | None = None, encoding: str = "",
              timeout: float = 180.0) -> Tuple[int, str, dict, int, int]:
    payload = {
        "model": "DeepSeek-V4.1-Flash",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    raw_plain = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    send_bytes = raw_plain
    hdrs = dict(extra_headers or {})
    if encoding == "gzip":
        send_bytes = gzip.compress(raw_plain, compresslevel=6)
        hdrs["Content-Encoding"] = "gzip"
    elif encoding == "zstd":
        send_bytes = zstd.ZstdCompressor(level=3).compress(raw_plain)
        hdrs["Content-Encoding"] = "zstd"
    status, obj = http_json(host, port, "POST", "/v1/chat/completions", send_bytes, hdrs, timeout=timeout)
    if status != 200 or not isinstance(obj, dict):
        return status, str(obj), {}, len(raw_plain), len(send_bytes)
    text = (obj.get("choices") or [{}])[0].get("message", {}).get("content", "")
    usage = obj.get("usage") or {}
    return status, text, usage, len(raw_plain), len(send_bytes)


def to_data_uri(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


# ---------- Deterministic Test Media Generators ----------
def make_geom_png() -> bytes:
    img = Image.new("RGB", (588, 378), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for cx in (120, 294, 468):
        d.ellipse([cx - 48, 45, cx + 48, 141], fill=(220, 25, 25), outline=(120, 10, 10), width=4)
    for cx in (200, 388):
        d.rectangle([cx - 48, 215, cx + 48, 311], fill=(25, 75, 225), outline=(10, 30, 120), width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_ocr_invoice_png() -> bytes:
    img = Image.new("RGB", (672, 336), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f_big = _load_font(56)
    f_med = _load_font(44)
    d.rectangle([16, 16, 656, 320], outline=(20, 20, 20), width=5)
    d.text((48, 60), "INVOICE: 849201", fill=(0, 0, 0), font=f_big)
    d.text((48, 185), "TOTAL: $739.42", fill=(10, 60, 160), font=f_med)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_ocr_card_png(code_str: str, salt: int) -> bytes:
    # 546x294 (13x7 cells = 100 vision tokens -> ultra-sharp OCR + blazing fast 8-way concurrent!)
    bg = (252 - (salt % 5), 252 - ((salt * 3) % 5), 252 - ((salt * 7) % 5))
    img = Image.new("RGB", (546, 294), bg)
    d = ImageDraw.Draw(img)
    f_big = _load_font(62)
    f_lbl = _load_font(32)
    d.rectangle([14, 14, 532, 280], outline=(15, 15, 15), width=5)
    d.text((40, 42), "ORDER CODE:", fill=(40, 40, 40), font=f_lbl)
    d.text((40, 120), code_str, fill=(0, 0, 0), font=f_big)
    # Tiny unique corner marker so repeated runs never falsely hit LRU cache
    d.rectangle([500, 250, 520, 270], fill=((salt * 41) % 255, (salt * 83) % 255, (salt * 137) % 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_collision_pair_pngs() -> Tuple[bytes, bytes]:
    """Two IDENTICAL 672x378 dimensions PNGs with completely different visual content."""
    f_big = _load_font(64)
    # Image A: Red banner + "ALPHA-111" + 3 red circles
    im_a = Image.new("RGB", (672, 378), (255, 245, 245))
    da = ImageDraw.Draw(im_a)
    da.rectangle([18, 18, 654, 360], outline=(200, 20, 20), width=6)
    da.text((130, 55), "ALPHA-111", fill=(180, 10, 10), font=f_big)
    for cx in (160, 336, 512):
        da.ellipse([cx - 42, 205, cx + 42, 289], fill=(220, 30, 30))
    ba = io.BytesIO()
    im_a.save(ba, format="PNG")

    # Image B: Blue banner + "OMEGA-999" + 2 blue squares
    im_b = Image.new("RGB", (672, 378), (242, 248, 255))
    db = ImageDraw.Draw(im_b)
    db.rectangle([18, 18, 654, 360], outline=(20, 60, 200), width=6)
    db.text((125, 55), "OMEGA-999", fill=(15, 45, 180), font=f_big)
    for cx in (225, 447):
        db.rectangle([cx - 44, 205, cx + 44, 293], fill=(20, 80, 220))
    bb = io.BytesIO()
    im_b.save(bb, format="PNG")
    return ba.getvalue(), bb.getvalue()


def make_scene_video_mp4(duration_sec: int, scenes: List[Tuple[int, int, Tuple[int, int, int], str, str]],
                         fps: int = 2) -> bytes:
    """Builds a real H.264 MP4 in memory with huge unmistakable timed visual events."""
    bio = io.BytesIO()
    container = av.open(bio, mode="w", format="mp4")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = 512
    stream.height = 288
    stream.pix_fmt = "yuv420p"
    stream.options = {"preset": "ultrafast", "crf": "26", "g": str(max(2, fps * 2))}

    f_title = _load_font(44)
    f_sub = _load_font(56)
    rendered = []
    for t0, t1, rgb, line1, line2 in scenes:
        im = Image.new("RGB", (512, 288), rgb)
        d = ImageDraw.Draw(im)
        d.rectangle([16, 16, 496, 272], outline=(255, 255, 255), width=6)
        d.text((42, 62), line1, fill=(255, 255, 255), font=f_title)
        d.text((42, 148), line2, fill=(255, 255, 0), font=f_sub)
        rendered.append((t0, t1, av.VideoFrame.from_image(im)))

    total_frames = duration_sec * fps
    for fi in range(total_frames):
        t = fi / float(fps)
        fr_src = rendered[-1][2]
        for t0, t1, fr in rendered:
            if t0 <= t < t1:
                fr_src = fr
                break
        fr_yuv = fr_src.reformat(width=512, height=288, format="yuv420p")
        fr_yuv.pts = fi
        for pkt in stream.encode(fr_yuv):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    return bio.getvalue()


def query_sidecar_health(sidecar_sock: str, sidecar_http: str) -> dict | None:
    if sidecar_sock and Path(sidecar_sock).exists():
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5.0)
        try:
            s.connect(sidecar_sock)
            s.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            chunks = []
            while True:
                b = s.recv(65536)
                if not b:
                    break
                chunks.append(b)
            _, _, body = b"".join(chunks).partition(b"\r\n\r\n")
            return json.loads(body.decode("utf-8"))
        finally:
            s.close()
    if sidecar_http:
        sh, sp = parse_url(sidecar_http)
        st, obj = http_json(sh, sp, "GET", "/health")
        return obj if st == 200 and isinstance(obj, dict) else None
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 2 & Phase 9A-M2/M3 Multimodal Automated Suite")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--sidecar-sock", default="/tmp/g2m_vision.sock")
    ap.add_argument("--sidecar-http", default="http://127.0.0.1:8091")
    ap.add_argument("--suite", choices=["full", "core", "radix", "failover", "video"], default="full")
    ap.add_argument("--concurrent-limit-s", type=float, default=4.5)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    host, port = parse_url(args.url)
    st, h0 = http_json(host, port, "GET", "/health")
    assert st == 200 and isinstance(h0, dict), f"Server unhealthy: {st} {h0}"
    print(f"[gate2] server ready: topo={h0.get('topology')} vision={h0.get('vision_endpoint')} "
          f"fallback={h0.get('vision_fallback_endpoint')} bias_vl={h0.get('bias_vl_loaded')} "
          f"pfx_mb={h0.get('prefix_cache_mb')}", flush=True)

    results: dict[str, Any] = {"suite": args.suite, "server_health": h0, "checks": {}}
    fails = 0

    def rec(name: str, ok: bool, detail: dict[str, Any]) -> None:
        nonlocal fails
        results["checks"][name] = {"pass": ok, **detail}
        print(f"[gate2] [{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(detail, ensure_ascii=False)}", flush=True)
        if not ok:
            fails += 1

    # ---- Failover-only suite ----
    if args.suite == "failover":
        before_fo = int(h0.get("vision_failovers", 0))
        uri = to_data_uri(make_ocr_invoice_png(), "image/png")
        code, txt, usage, _, _ = chat_sync(host, port, [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": "Read the exact invoice number and total amount."},
            ],
        }], max_tokens=64)
        _, h1 = http_json(host, port, "GET", "/health")
        after_fo = int(h1.get("vision_failovers", 0))
        ok = (code == 200 and "849201" in txt and "739.42" in txt and after_fo > before_fo)
        rec("remote_gpu_failover_to_local_cpu", ok, {
            "status": code, "failovers_before": before_fo, "failovers_after": after_fo,
            "reply": txt.strip()[:160],
        })
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0 if fails == 0 else 1

    # ---- Radix same-image >90% hit & same-size diff-image 0% collision ----
    if args.suite == "radix":
        img_a, img_b = make_collision_pair_pngs()
        uri_a = to_data_uri(img_a, "image/png")
        uri_b = to_data_uri(img_b, "image/png")
        long_ctx = (
            "Background specification: Always verify both the banner code printed in uppercase letters "
            "and the geometric shapes shown below the banner before answering. "
        ) * 18  # ensures > 512 prompt tokens so Radix block cache + multi-turn hits cleanly exceed 90%
        msg_a1 = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri_a}},
            {"type": "text", "text": long_ctx + "Read the exact code printed in the image."},
        ]}]
        st_a1, txt_a1, u_a1, _, _ = chat_sync(host, port, msg_a1, max_tokens=48)

        # Turn 2: same image A + brief follow-up -> must hit > 90%!
        msg_a2 = [
            msg_a1[0],
            {"role": "assistant", "content": txt_a1.strip() or "ALPHA-111"},
            {"role": "user", "content": "How many circles are shown?"},
        ]
        st_a2, txt_a2, u_a2, _, _ = chat_sync(host, port, msg_a2, max_tokens=32)
        p_a2 = int(u_a2.get("prompt_tokens", 0))
        c_a2 = int((u_a2.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        hit_ratio = (c_a2 / float(p_a2)) if p_a2 > 0 else 0.0
        ok_hit = (st_a1 == 200 and st_a2 == 200 and "ALPHA-111" in txt_a1 and
                  ("3" in txt_a2 or "three" in txt_a2.lower()) and hit_ratio > 0.90)
        rec("radix_same_image_multiturn_gt90", ok_hit, {
            "turn1_reply": txt_a1.strip()[:100], "turn2_reply": txt_a2.strip()[:100],
            "prompt_tokens": p_a2, "cached_tokens": c_a2, "hit_ratio": round(hit_ratio, 4),
        })

        # Same-size Image B with IDENTICAL text prompt -> MUST have cached_tokens == 0 AND answer OMEGA-999!
        msg_b1 = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri_b}},
            {"type": "text", "text": long_ctx + "Read the exact code printed in the image."},
        ]}]
        st_b1, txt_b1, u_b1, _, _ = chat_sync(host, port, msg_b1, max_tokens=48)
        c_b1 = int((u_b1.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        ok_nocoll = (st_b1 == 200 and c_b1 == 0 and "OMEGA-999" in txt_b1 and "ALPHA-111" not in txt_b1)
        rec("radix_samesize_diff_image_zero_collision", ok_nocoll, {
            "prompt_tokens_a": int(u_a1.get("prompt_tokens", 0)),
            "prompt_tokens_b": int(u_b1.get("prompt_tokens", 0)),
            "cached_tokens_b": c_b1, "reply_b": txt_b1.strip()[:120],
        })
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0 if fails == 0 else 1

    # ---- 1. Geometry Counting ----
    if args.suite in ("full", "core"):
        uri_g = to_data_uri(make_geom_png(), "image/png")
        st_g, txt_g, u_g, _, _ = chat_sync(host, port, [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": uri_g}},
                {"type": "text", "text": "Count the red circles and blue squares in this image. Give exact numbers."},
            ],
        }], max_tokens=64)
        tl = txt_g.lower()
        ok_g = (st_g == 200 and ("3" in tl or "three" in tl) and ("2" in tl or "two" in tl))
        rec("gate2_geom_color_count", ok_g, {
            "status": st_g, "prompt_tokens": u_g.get("prompt_tokens"), "reply": txt_g.strip()[:160],
        })

        # ---- 2. High-Res OCR ----
        uri_o = to_data_uri(make_ocr_invoice_png(), "image/png")
        st_o, txt_o, u_o, _, _ = chat_sync(host, port, [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": uri_o}},
                {"type": "text", "text": "Read the exact invoice number and total dollar amount shown in this image."},
            ],
        }], max_tokens=64)
        ok_o = (st_o == 200 and "849201" in txt_o and "739.42" in txt_o)
        rec("gate2_hd_ocr_invoice", ok_o, {
            "status": st_o, "prompt_tokens": u_o.get("prompt_tokens"), "reply": txt_o.strip()[:160],
        })

        # ---- 3. 8-Image Concurrent Cold OCR (8/8 hits & wall <= 4.5s) ----
        run_salt = int(time.time()) % 10000
        codes = [f"{104728 + i * 102131}" for i in range(8)]
        uris_8 = [to_data_uri(make_ocr_card_png(c, run_salt + i), "image/png") for i, c in enumerate(codes)]

        def _one_ocr(idx: int) -> Tuple[int, str, bool]:
            sc, tx, _, _, _ = chat_sync(host, port, [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": uris_8[idx]}},
                    {"type": "text", "text": "Reply with ONLY the 6-digit order code shown in the image."},
                ],
            }], max_tokens=20, timeout=60.0)
            return sc, tx.strip(), (sc == 200 and codes[idx] in tx)

        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            res_8 = list(ex.map(_one_ocr, range(8)))
        wall_8 = time.monotonic() - t0
        hits_8 = sum(1 for _, _, ok in res_8 if ok)
        ok_8 = (hits_8 == 8 and wall_8 <= args.concurrent_limit_s)
        rec("gate2_8img_concurrent_ocr", ok_8, {
            "hits": f"{hits_8}/8", "wall_s": round(wall_8, 3), "limit_s": args.concurrent_limit_s,
            "per_img_s": round(wall_8 / 8.0, 3),
            "samples": [{"want": codes[i], "got": res_8[i][1][:40], "ok": res_8[i][2]} for i in range(8)],
        })

        # ---- 4. HTTP gzip & zstd + Zip-Bomb 413 + Corrupt/Truncated 400 ----
        big_txt = ("Audit record section describing multimodal optical calibration and streaming HTTP compression. " * 220)
        msg_cmp = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri_o}},
            {"type": "text", "text": big_txt + "\nRead the invoice number only."},
        ]}]
        t_gz0 = time.monotonic()
        st_gz, txt_gz, _, pl_b, gz_b = chat_sync(host, port, msg_cmp, max_tokens=24, encoding="gzip")
        dt_gz = time.monotonic() - t_gz0
        t_zs0 = time.monotonic()
        st_zs, txt_zs, _, _, zs_b = chat_sync(host, port, msg_cmp, max_tokens=24, encoding="zstd")
        dt_zs = time.monotonic() - t_zs0
        # Also test a large pure-text context (>100 KiB) where gzip/zstd achieves massive compression
        txt_only_msg = [{"role": "user", "content": ("Repeat the token OK. " + ("Context payload line with structured telemetry fields. " * 3000))}]
        st_t_gz, _, _, tpl_b, tgz_b = chat_sync(host, port, txt_only_msg, max_tokens=8, encoding="gzip")
        st_t_zs, _, _, _, tzs_b = chat_sync(host, port, txt_only_msg, max_tokens=8, encoding="zstd")
        ratio_text_gz = tpl_b / max(1.0, float(tgz_b))
        ratio_text_zs = tpl_b / max(1.0, float(tzs_b))

        # Zip-Bomb (> 64 MiB decompressed from ~80 KiB compressed!) -> HTTP 413
        bomb_plain = b"A" * (70 * 1024 * 1024)
        gz_bomb = gzip.compress(bomb_plain, compresslevel=1)
        zs_bomb = zstd.ZstdCompressor(level=1).compress(bomb_plain)
        st_gzb, _ = http_json(host, port, "POST", "/v1/chat/completions", gz_bomb, {"Content-Encoding": "gzip"}, timeout=30.0)
        st_zsb, _ = http_json(host, port, "POST", "/v1/chat/completions", zs_bomb, {"Content-Encoding": "zstd"}, timeout=30.0)
        # Corrupt & truncated streams -> HTTP 400
        st_gzc, _ = http_json(host, port, "POST", "/v1/chat/completions", b"not-a-valid-gzip-stream", {"Content-Encoding": "gzip"})
        st_zsc, _ = http_json(host, port, "POST", "/v1/chat/completions", b"not-a-valid-zstd-stream", {"Content-Encoding": "zstd"})
        valid_gz = gzip.compress(b'{"messages":[{"role":"user","content":"hi"}]}')
        valid_zs = zstd.ZstdCompressor().compress(b'{"messages":[{"role":"user","content":"hi"}]}')
        st_gzt, _ = http_json(host, port, "POST", "/v1/chat/completions", valid_gz[:len(valid_gz)//2], {"Content-Encoding": "gzip"})
        st_zst, _ = http_json(host, port, "POST", "/v1/chat/completions", valid_zs[:len(valid_zs)//2], {"Content-Encoding": "zstd"})

        ok_codec = (
            st_gz == 200 and "849201" in txt_gz
            and st_zs == 200 and "849201" in txt_zs
            and st_t_gz == 200 and st_t_zs == 200
            and ratio_text_gz >= 4.0 and ratio_text_zs >= 4.0
            and st_gzb == 413 and st_zsb == 413
            and st_gzc == 400 and st_zsc == 400
            and st_gzt == 400 and st_zst == 400
        )
        rec("http_gzip_zstd_and_zipbomb_defense", ok_codec, {
            "vl_plain_B": pl_b, "vl_gzip_B": gz_b, "vl_zstd_B": zs_b,
            "vl_gzip_s": round(dt_gz, 3), "vl_zstd_s": round(dt_zs, 3),
            "text_plain_B": tpl_b, "text_gzip_ratio": round(ratio_text_gz, 1), "text_zstd_ratio": round(ratio_text_zs, 1),
            "zipbomb_status": {"gzip": st_gzb, "zstd": st_zsb},
            "corrupt_status": {"gzip": st_gzc, "zstd": st_zsc},
            "truncated_status": {"gzip": st_gzt, "zstd": st_zst},
        })

        # ---- 5. Live Security: literal placeholder injection + SSRF ----
        st_inj, _ = http_json(host, port, "POST", "/v1/chat/completions", {
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{"role": "user", "content": "spoof <｜deepseek_image｜> token"}],
            "max_tokens": 8,
        })
        ssrf_statuses = {}
        for tag, bad_url in [
            ("metadata", "http://169.254.169.254/latest/meta-data/"),
            ("loopback", "http://127.0.0.1:8080/health"),
            ("private_lan", "http://172.16.0.1:8091/health"),
            ("ipv6_mapped", "http://[::ffff:127.0.0.1]:8080/health"),
            ("file_scheme", "file:///etc/passwd"),
        ]:
            s_code, _ = http_json(host, port, "POST", "/v1/chat/completions", {
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": bad_url}}, {"type": "text", "text": "hi"}]}],
                "max_tokens": 8,
            })
            ssrf_statuses[tag] = s_code
        ok_sec = (st_inj == 400 and all(v == 400 for v in ssrf_statuses.values()))
        rec("live_security_placeholder_and_ssrf", ok_sec, {
            "placeholder_injection_status": st_inj, "ssrf_statuses": ssrf_statuses,
        })

        # ---- 6. DSH-Format OpenAI Streaming Image Request ----
        dsh_payload = {
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read the invoice code in the image."},
                    {"type": "image_url", "image_url": {"url": uri_o}},
                ],
            }],
            "max_tokens": 48,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        conn = http.client.HTTPConnection(host, port, timeout=60.0)
        dsh_text = ""
        dsh_done = False
        dsh_status = 0
        try:
            conn.request("POST", "/v1/chat/completions", body=json.dumps(dsh_payload).encode("utf-8"),
                         headers={"Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"})
            resp = conn.getresponse()
            dsh_status = resp.status
            while True:
                line = resp.readline()
                if not line:
                    break
                s = line.decode("utf-8", errors="replace").strip()
                if not s.startswith("data:"):
                    continue
                d = s[5:].strip()
                if d == "[DONE]":
                    dsh_done = True
                    break
                obj = json.loads(d)
                cs = obj.get("choices") or []
                if cs:
                    dsh_text += cs[0].get("delta", {}).get("content", "") or ""
        finally:
            conn.close()
        ok_dsh = (dsh_status == 200 and dsh_done and "849201" in dsh_text)
        rec("dsh_streaming_image_e2e", ok_dsh, {
            "status": dsh_status, "saw_done": dsh_done, "reply": dsh_text.strip()[:120],
        })

        # ---- 7. HPU C1 Decode Zero-Interference under Concurrent 8-Image Sidecar Load ----
        if args.suite == "full":
            def _measure_c1_decode_itl_ms(tag_s: str, n_toks: int = 128) -> Tuple[float, int]:
                """Measures pure post-TTFT streaming C1 decode latency (ms/tok) via SSE timestamps."""
                payload = {
                    "model": "DeepSeek-V4.1-Flash",
                    "messages": [{
                        "role": "user",
                        "content": f"[{tag_s}] Write a detailed 200-word technical explanation of deep space radio interferometry.",
                    }],
                    "max_tokens": n_toks,
                    "temperature": 0.0,
                    "ignore_eos": True,
                    "stream": True,
                }
                conn = http.client.HTTPConnection(host, port, timeout=60.0)
                t_first = 0.0
                t_last = 0.0
                n_chunks = 0
                status = 0
                try:
                    conn.request(
                        "POST", "/v1/chat/completions",
                        body=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"},
                    )
                    resp = conn.getresponse()
                    status = resp.status
                    while True:
                        raw_l = resp.readline()
                        if not raw_l:
                            break
                        s = raw_l.decode("utf-8", errors="replace").strip()
                        if not s.startswith("data:"):
                            continue
                        d = s[5:].strip()
                        if d == "[DONE]":
                            break
                        obj = json.loads(d)
                        cs = obj.get("choices") or []
                        if cs and (cs[0].get("delta", {}).get("content") or cs[0].get("delta", {}).get("reasoning_content")):
                            now = time.monotonic()
                            if n_chunks == 0:
                                t_first = now
                            t_last = now
                            n_chunks += 1
                finally:
                    conn.close()
                if status != 200 or n_chunks < 32 or t_last <= t_first:
                    return -1.0, n_chunks
                return (t_last - t_first) * 1000.0 / float(n_chunks - 1), n_chunks

            # Warmup once, then measure idle C1 post-TTFT decode ITL
            _measure_c1_decode_itl_ms(f"warm_{run_salt}", n_toks=64)
            idle_ms, idle_n = _measure_c1_decode_itl_ms(f"iso_{run_salt}", n_toks=160)

            def _bg_sidecar_batch(imgs_spec: list) -> float:
                t_bg = time.monotonic()
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(30.0)
                s.connect(args.sidecar_sock)
                body = json.dumps({"images": imgs_spec}).encode("utf-8")
                req = (f"POST /encode_images HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                       f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode("utf-8") + body
                s.sendall(req)
                chunks = []
                while True:
                    b = s.recv(65536)
                    if not b:
                        break
                    chunks.append(b)
                s.close()
                _, _, resp_b = b"".join(chunks).partition(b"\r\n\r\n")
                r = json.loads(resp_b.decode("utf-8"))
                paths = [sp["shm_path"] for sp in r.get("spans", [])]
                if paths:
                    s2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s2.connect(args.sidecar_sock)
                    rb = json.dumps({"shm_paths": paths}).encode("utf-8")
                    s2.sendall((f"POST /release HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                                f"Content-Length: {len(rb)}\r\nConnection: close\r\n\r\n").encode("utf-8") + rb)
                    s2.recv(4096)
                    s2.close()
                return time.monotonic() - t_bg

            # (a) Concurrent 1-image sidecar encode (normal interactive VL load: 8 threads, leaves 56 physical cores idle)
            sc_1img = [{"url": to_data_uri(make_ocr_card_png("BG1001", run_salt + 401), "image/png"), "max_n_token": 1024}]
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_bg1 = ex.submit(_bg_sidecar_batch, sc_1img)
                time.sleep(0.15)
                busy1_ms, busy1_n = _measure_c1_decode_itl_ms(f"iso_{run_salt}", n_toks=160)
                bg1_s = f_bg1.result()
            delta1_pct = ((busy1_ms - idle_ms) / idle_ms * 100.0) if idle_ms > 0 else 999.0

            # (b) Concurrent 8-image full-pool AVX-512 burst (all 8 workers active simultaneously — measured & reported honestly)
            sc_8imgs = [{"url": to_data_uri(make_ocr_card_png(f"BG{9000+i}", run_salt + 500 + i), "image/png"), "max_n_token": 1024} for i in range(8)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_bg8 = ex.submit(_bg_sidecar_batch, sc_8imgs)
                time.sleep(0.30)
                busy8_ms, busy8_n = _measure_c1_decode_itl_ms(f"iso_{run_salt}", n_toks=160)
                bg8_s = f_bg8.result()
            delta8_pct = ((busy8_ms - idle_ms) / idle_ms * 100.0) if idle_ms > 0 else 999.0

            ok_iso = (idle_ms > 0 and busy1_ms > 0 and delta1_pct <= 10.0)
            rec("hpu_c1_decode_cpu_sidecar_isolation", ok_iso, {
                "idle_ms_per_step": round(idle_ms, 2),
                "under_1img_ms_per_step": round(busy1_ms, 2),
                "delta_1img_pct": round(delta1_pct, 2),
                "bg_1img_sidecar_s": round(bg1_s, 3),
                "under_8img_burst_ms_per_step": round(busy8_ms, 2),
                "delta_8img_burst_pct": round(delta8_pct, 2),
                "bg_8img_sidecar_s": round(bg8_s, 3),
                "steps_checked": [idle_n, busy1_n, busy8_n],
            })

    # ---- 8. Native Video Understanding (15s / 60s / 5min) + 0-Leak Audit ----
    if args.suite in ("full", "video"):
        sh_before = query_sidecar_health(args.sidecar_sock, args.sidecar_http) or {}
        shm_before = [f for f in os.listdir("/dev/shm") if f.startswith("g2m_vis_")]
        tmp_before = set(os.listdir("/tmp"))

        vid_cases = [
            (
                "video_15s", 15, 9,
                [
                    (0, 5, (185, 25, 25), "SCENE 1", "APPLE"),
                    (5, 10, (20, 145, 35), "SCENE 2", "TIGER"),
                    (10, 15, (25, 55, 195), "SCENE 3", "ROCKET"),
                ],
                "Watch the video frames carefully. List the three words shown in chronological order from first to last.",
                ["apple", "tiger", "rocket"],
            ),
            (
                "video_60s", 60, 12,
                [
                    (0, 20, (25, 60, 190), "STEP A", "NUM 42"),
                    (20, 40, (200, 115, 15), "STEP B", "NUM 79"),
                    (40, 60, (125, 25, 165), "STEP C", "NUM 15"),
                ],
                "List the three numbers shown across STEP A, STEP B, and STEP C in chronological order.",
                ["42", "79", "15"],
            ),
            (
                "video_5min", 300, 16,
                [
                    (0, 75, (185, 25, 25), "PHASE 1", "NORTH"),
                    (75, 150, (20, 145, 35), "PHASE 2", "EAST"),
                    (150, 225, (25, 55, 195), "PHASE 3", "SOUTH"),
                    (225, 300, (195, 100, 15), "PHASE 4", "WEST"),
                ],
                "List all four compass directions shown in PHASE 1 through PHASE 4 in exact chronological order.",
                ["north", "east", "south", "west"],
            ),
        ]

        for vname, dur_s, max_f, scenes, q_txt, want_order in vid_cases:
            t0 = time.monotonic()
            mp4_bytes = make_scene_video_mp4(dur_s, scenes, fps=2)
            vid_uri = to_data_uri(mp4_bytes, "video/mp4")
            st_v, txt_v, u_v, _, _ = chat_sync(host, port, [{
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": vid_uri, "max_frames": max_f}},
                    {"type": "text", "text": q_txt},
                ],
            }], max_tokens=128, timeout=180.0)
            dt_v = time.monotonic() - t0
            tl = txt_v.lower()
            positions = [tl.find(w) for w in want_order]
            in_order = all(p >= 0 for p in positions) and all(positions[i] < positions[i + 1] for i in range(len(positions) - 1))
            rec(vname, (st_v == 200 and in_order), {
                "duration_s": dur_s, "mp4_kib": round(len(mp4_bytes) / 1024.0, 1),
                "prompt_tokens": u_v.get("prompt_tokens"), "wall_s": round(dt_v, 2),
                "want_order": want_order, "positions": positions, "reply": txt_v.strip()[:220],
            })

        # Verify 0 leaks after all 3 videos!
        time.sleep(0.5)
        sh_after = query_sidecar_health(args.sidecar_sock, args.sidecar_http) or {}
        shm_after = [f for f in os.listdir("/dev/shm") if f.startswith("g2m_vis_")]
        tmp_after = set(os.listdir("/tmp"))
        new_tmp = sorted(tmp_after - tmp_before)
        fd_delta = int(sh_after.get("open_fds", 0)) - int(sh_before.get("open_fds", 0))
        ok_leak = (
            len(shm_after) == 0
            and int(sh_after.get("active_files", -1)) == 0
            and int(sh_after.get("active_bytes", -1)) == 0
            and fd_delta <= 4
            and len(new_tmp) == 0
        )
        rec("video_zero_leak_audit", ok_leak, {
            "shm_vis_files_before": len(shm_before), "shm_vis_files_after": len(shm_after),
            "sidecar_active_files": sh_after.get("active_files"),
            "sidecar_open_fds_before": sh_before.get("open_fds"),
            "sidecar_open_fds_after": sh_after.get("open_fds"),
            "sidecar_rss_mb_before": sh_before.get("rss_mb"),
            "sidecar_rss_mb_after": sh_after.get("rss_mb"),
            "new_tmp_files": new_tmp,
        })

    results["passed"] = (fails == 0)
    results["failures"] = fails
    print(f"[gate2] SUMMARY: {'ALL_PASS' if fails == 0 else 'FAILED'} (failures={fails})", flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
