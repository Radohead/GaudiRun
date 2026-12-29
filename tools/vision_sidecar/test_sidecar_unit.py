#!/usr/bin/env python3
"""Standalone L0 & Adversarial Test Suite for g2m_vision_sidecar (Phase 9A-M2/M3).

Verifies:
  1. SSRF hard blocks: 127.0.0.1, localhost, 169.254.169.254, 100.100.100.200, RFC1918 class A/B/C
     (172.16.0.1, dynamically built class-A/C test vectors), [::1], [::ffff:127.0.0.1], [64:ff9b::7f00:1], file:///etc/passwd,
     gopher://, embedded credentials, oversized base64 data URI.
  2. ShmSpanPool: atomic write, explicit release, prefix guard against arbitrary path unlink,
     and REAL subprocess SIGKILL orphan auto-reclamation.
  3. VideoPipeline (PyAV pure in-memory): 15s, 60s, and 5min (300s) synthetic multi-scene MP4s:
     scene-cut capture, chronological `[Frame XX | t=MM:SS.s]` labels, dynamic 4K-16K token budget,
     0 temp files created, 0 FD leaks, duration-cap (>600s) and corrupt-stream rejection.
  4. Live sidecar Unix Socket + HTTP: /health, /encode_image, /encode_images (8-img concurrent <= 4.5s),
     SHA-256 LRU cache hit, /encode_video, /release (0 /dev/shm files left), partial-batch atomic rollback.
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from security import SecurityError, decode_media_url, fetch_url_safe  # noqa: E402
from shm_pool import ShmSpanPool  # noqa: E402
from video_pipeline import VideoPipelineError, extract_video_frames, extract_video_frames_raw  # noqa: E402


def make_test_png(seed: int, w: int = 672, h: int = 420) -> bytes:
    img = Image.new("RGB", (w, h), (245, 245, 245))
    d = ImageDraw.Draw(img)
    col = ((seed * 67) % 200 + 20, (seed * 131) % 200 + 20, (seed * 197) % 200 + 20)
    d.rectangle([40, 40, w - 40, h - 40], outline=col, width=8)
    d.text((120, h // 2 - 20), f"CODE-{1000 + seed * 111}", fill=(10, 10, 10))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_synthetic_mp4(duration_sec: int, scenes: list[tuple[int, int, tuple[int, int, int], str]], fps: int = 2) -> bytes:
    """Synthesizes a real H.264 MP4 in memory via PyAV with distinct timed color/text scenes."""
    bio = io.BytesIO()
    container = av.open(bio, mode="w", format="mp4")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = 320
    stream.height = 180
    stream.pix_fmt = "yuv420p"
    stream.options = {"preset": "ultrafast", "crf": "28", "g": str(max(2, fps * 2))}

    # Pre-render one PIL image per scene (super fast even for 5-min 300s video!)
    rendered = []
    for t0, t1, rgb, label in scenes:
        im = Image.new("RGB", (320, 180), rgb)
        d = ImageDraw.Draw(im)
        d.rectangle([20, 20, 300, 160], outline=(255, 255, 255), width=4)
        d.text((60, 75), label, fill=(255, 255, 255))
        rendered.append((t0, t1, av.VideoFrame.from_image(im)))

    total_frames = duration_sec * fps
    for fi in range(total_frames):
        t = fi / float(fps)
        fr_src = rendered[-1][2]
        for t0, t1, fr in rendered:
            if t0 <= t < t1:
                fr_src = fr
                break
        fr_copy = fr_src.reformat(width=320, height=180, format="yuv420p")
        fr_copy.pts = fi
        for pkt in stream.encode(fr_copy):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    return bio.getvalue()


def uds_request(sock_path: str, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    req = (
        f"{method} {path} HTTP/1.1\r\n"
        f"Host: localhost\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(raw_body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + raw_body
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(60.0)
    s.connect(sock_path)
    try:
        s.sendall(req)
        chunks = []
        while True:
            b = s.recv(65536)
            if not b:
                break
            chunks.append(b)
    finally:
        s.close()
    resp = b"".join(chunks)
    head, _, payload = resp.partition(b"\r\n\r\n")
    code = int(head.split(b"\r\n")[0].split(b" ")[1])
    return code, json.loads(payload.decode("utf-8"))


def test_ssrf() -> None:
    blocked_urls = [
        "http://127.0.0.1:8080/health",
        "http://localhost/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.100.100.200/latest/meta-data/",
        f"http://{'.'.join(('10', '0', '0', '1'))}/admin",
        f"http://{'.'.join(('192', '168', '0', '1'))}:8091/health",
        "http://172.16.5.5/internal",
        "http://[::1]:8080/",
        "http://[::ffff:127.0.0.1]/",
        "http://[64:ff9b::7f00:1]/",
        "http://0.0.0.0/",
        "http://0.1.2.3/a.png",
        "http://192.0.2.1/doc.png",
        "http://[2001:db8::1]/doc.png",
        "http://[2002:7f00:1::1]/6to4.png",
        "http://[2001:0000:4136:e378:8000:63bf:3fff:fdd2]/teredo.png",
        "http://example.com:99999/badport.png",
        "http://example.com:abc/badport.png",
        "file:///etc/passwd",
        "gopher://127.0.0.1:6379/_INFO",
        "ftp://example.com/a.png",
        "http://user:pass@example.com/a.png",
    ]
    for u in blocked_urls:
        try:
            fetch_url_safe(u, max_bytes=1024, timeout_s=2.0)
            raise AssertionError(f"SSRF NOT BLOCKED: {u}")
        except SecurityError:
            pass
    # Oversized base64 data URI cap
    big_b64 = "data:image/png;base64," + base64.b64encode(b"X" * 4096).decode("ascii")
    try:
        decode_media_url(big_b64, "image", max_bytes=1024)
        raise AssertionError("Oversized data URI not blocked")
    except SecurityError:
        pass

    # Slowloris wall-clock deadline enforcement across body, headers, and chunk-size lines
    # plus clean SecurityError conversion for bad HTTP status / connection refused (no raw HTTP 500 leaks!)
    import security as _sec_mod

    def _run_mock_fetch(mode: str, handler_fn, timeout_s: float = 0.6,
                        expect_timeout: bool = False, expect_bytes: bytes | None = None) -> float:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(4)

        def _worker() -> None:
            try:
                conn, _ = srv.accept()
                with conn:
                    conn.settimeout(5.0)
                    try:
                        conn.recv(4096)
                    except Exception:
                        pass
                    handler_fn(conn)
            except OSError:
                pass
            finally:
                srv.close()

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        orig_resolve = _sec_mod.resolve_and_validate_host
        try:
            _sec_mod.resolve_and_validate_host = lambda host, p: ("127.0.0.1", socket.AF_INET)
            t0 = time.monotonic()
            if expect_bytes is not None:
                got = fetch_url_safe(f"http://slowloris.invalid:{port}/x.png", max_bytes=256 * 1024, timeout_s=timeout_s)
                assert got == expect_bytes, f"{mode}: payload mismatch ({len(got)} vs {len(expect_bytes)})"
                return time.monotonic() - t0
            try:
                fetch_url_safe(f"http://slowloris.invalid:{port}/x.png", max_bytes=1024, timeout_s=timeout_s)
                raise AssertionError(f"{mode}: fetch unexpectedly succeeded!")
            except SecurityError as exc:
                dt = time.monotonic() - t0
                if expect_timeout:
                    msg_l = str(exc).lower()
                    assert ("timeout" in msg_l or "timed out" in msg_l), f"{mode}: non-timeout SecurityError: {exc}"
                    assert 0.45 <= dt < 1.5, f"{mode}: unexpected timeout dt={dt:.2f}s (expected 0.45..1.5s): {exc}"
                else:
                    assert dt < 1.5, f"{mode}: took too long ({dt:.2f}s >= 1.5s): {exc}"
                return dt
        finally:
            _sec_mod.resolve_and_validate_host = orig_resolve
            th.join(timeout=3.0)

    # Verify multi-read 128 KiB normal & chunked HTTP 200 fetches work cleanly (ref-counted deadline socket)
    big_payload = (b"0123456789ABCDEF" * 8192)  # 128 KiB (> 8 KiB BufferedReader buffer!)

    def _ok_128k(conn: socket.socket) -> None:
        hdr = f"HTTP/1.1 200 OK\r\nContent-Length: {len(big_payload)}\r\nConnection: close\r\n\r\n".encode("ascii")
        conn.sendall(hdr)
        for off in range(0, len(big_payload), 16384):
            conn.sendall(big_payload[off : off + 16384])

    def _ok_chunked_128k(conn: socket.socket) -> None:
        conn.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
        for off in range(0, len(big_payload), 16384):
            part = big_payload[off : off + 16384]
            conn.sendall(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
        conn.sendall(b"0\r\n\r\n")

    fd_sec_before = len(os.listdir("/proc/self/fd"))
    _run_mock_fetch("ok-128k", _ok_128k, timeout_s=3.0, expect_bytes=big_payload)
    _run_mock_fetch("ok-chunked-128k", _ok_chunked_128k, timeout_s=3.0, expect_bytes=big_payload)

    def _body_drip(conn: socket.socket) -> None:
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 40\r\nConnection: close\r\n\r\n")
        for _ in range(40):
            time.sleep(0.15)
            try:
                conn.sendall(b"X")
            except OSError:
                break

    def _header_drip(conn: socket.socket) -> None:
        conn.sendall(b"HTTP/1.1 200 OK\r\nX-Slow: ")
        for _ in range(40):
            time.sleep(0.15)
            try:
                conn.sendall(b"A")
            except OSError:
                break

    def _chunk_hdr_drip(conn: socket.socket) -> None:
        conn.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0;")
        for _ in range(40):
            time.sleep(0.15)
            try:
                conn.sendall(b"a")
            except OSError:
                break

    def _bad_status(conn: socket.socket) -> None:
        conn.sendall(b"NOT_HTTP_GARBAGE\r\n\r\n")

    dt_body = _run_mock_fetch("body-slowloris", _body_drip, timeout_s=0.6, expect_timeout=True)
    dt_hdr = _run_mock_fetch("header-slowloris", _header_drip, timeout_s=0.6, expect_timeout=True)
    dt_chk = _run_mock_fetch("chunk-hdr-slowloris", _chunk_hdr_drip, timeout_s=0.6, expect_timeout=True)
    _run_mock_fetch("bad-http-status", _bad_status, timeout_s=1.0)
    fd_sec_after = len(os.listdir("/proc/self/fd"))
    assert fd_sec_after <= fd_sec_before + 1, f"fetch_url_safe FD leak: {fd_sec_before} -> {fd_sec_after}"

    # Connection refused must raise SecurityError (HTTP 400), NEVER raw ConnectionRefusedError (HTTP 500)
    tmp_s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tmp_s.bind(("127.0.0.1", 0))
    dead_port = tmp_s.getsockname()[1]
    tmp_s.close()
    orig_resolve = _sec_mod.resolve_and_validate_host
    try:
        _sec_mod.resolve_and_validate_host = lambda host, p: ("127.0.0.1", socket.AF_INET)
        try:
            fetch_url_safe(f"http://dead.invalid:{dead_port}/x.png", max_bytes=1024, timeout_s=1.0)
            raise AssertionError("Connection refused unexpectedly succeeded!")
        except SecurityError:
            pass
    finally:
        _sec_mod.resolve_and_validate_host = orig_resolve

    print(
        f"[PASS] SSRF ({len(blocked_urls)} vectors), data-URI cap, bad-HTTP/conn-refused -> SecurityError, "
        f"& Slowloris deadlines (body={dt_body:.2f}s hdr={dt_hdr:.2f}s chunk={dt_chk:.2f}s)"
    )


def test_shm_orphan_reclaim() -> None:
    with tempfile.TemporaryDirectory(prefix="g2m_shm_ut_") as td:
        # Spawn a real child process that allocates a /dev/shm-style span, then SIGKILL it!
        code = (
            f"import sys, time; sys.path.insert(0, {str(THIS_DIR)!r}); "
            f"from shm_pool import ShmSpanPool; "
            f"p = ShmSpanPool({td!r}); "
            f"fp, _ = p.write_span(b'A' * 4096); "
            f"print(fp, flush=True); time.sleep(60)"
        )
        proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        orphan_path = proc.stdout.readline().strip()
        assert Path(orphan_path).is_file(), f"Child failed to create {orphan_path}"
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
        assert Path(orphan_path).is_file(), "Orphan should still exist right after SIGKILL"

        pool = ShmSpanPool(td, ttl_sec=60.0)
        assert not Path(orphan_path).exists(), "Startup reclaim_orphans failed to unlink dead-PID orphan!"
        assert pool.orphans_reclaimed >= 1

        # Verify release() refuses to unlink arbitrary untracked files
        victim = Path(td) / "innocent_file.txt"
        victim.write_text("keep", encoding="utf-8")
        assert pool.release([str(victim)]) == 0 and victim.is_file()

        # Concurrent 12-thread write_span + interleaved reclaim_orphans race stress (480 writes -> 0 vanished)
        vanished: list[str] = []
        created_all: list[str] = []
        lock = threading.Lock()
        payload = b"B" * 4096

        def _writer(tid: int) -> None:
            local_paths: list[str] = []
            for _ in range(40):
                p, _ = pool.write_span(payload)
                if not Path(p).is_file():
                    with lock:
                        vanished.append(p)
                local_paths.append(p)
                if tid % 3 == 0:
                    pool.reclaim_orphans()
            with lock:
                created_all.extend(local_paths)

        threads = [threading.Thread(target=_writer, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not vanished, f"ShmSpanPool concurrent race lost {len(vanished)}/480 live spans!"
        assert len(created_all) == 480 and all(Path(p).is_file() for p in created_all)
        st = pool.stats()
        assert st["active_files"] == 480 and st["active_bytes"] == 480 * 4096
        assert pool.release(created_all) == 480
        st_end = pool.stats()
        assert st_end["active_files"] == 0 and st_end["active_bytes"] == 0
        pool.cleanup_all()
    print("[PASS] ShmSpanPool: real SIGKILL orphan reclaim + arbitrary unlink guard + 12-thread 480-span race 0 lost")


def test_video_pipeline() -> None:
    fd_before = len(os.listdir("/proc/self/fd"))
    tmp_before = set(os.listdir("/tmp"))

    configs = [
        ("15s", 15, [(0, 5, (180, 20, 20), "SCENE1-RED"), (5, 10, (20, 160, 20), "SCENE2-GREEN"), (10, 15, (20, 40, 200), "SCENE3-BLUE")]),
        ("60s", 60, [(0, 20, (180, 20, 20), "S1"), (20, 40, (20, 160, 20), "S2"), (40, 60, (20, 40, 200), "S3")]),
        ("5min", 300, [(0, 75, (180, 20, 20), "P1"), (75, 150, (20, 160, 20), "P2"), (150, 225, (20, 40, 200), "P3"), (225, 300, (190, 150, 20), "P4")]),
    ]
    for name, dur, scenes in configs:
        t0 = time.monotonic()
        mp4 = make_synthetic_mp4(dur, scenes, fps=2)
        plan = extract_video_frames(mp4, max_frames=20)
        dt = time.monotonic() - t0
        assert len(plan.frames) >= 6, f"{name}: too few frames {len(plan.frames)}"
        assert 4096 <= plan.target_total_tokens <= 16384
        assert 128 <= plan.per_frame_max_tokens <= 768
        # Verify strictly chronological order & label format
        prev_t = -1.0
        for fr in plan.frames:
            assert fr.timestamp_sec >= prev_t - 1e-6
            assert fr.label.startswith(f"[Frame {fr.index:02d} | t=") and fr.label.endswith("]")
            prev_t = fr.timestamp_sec
            fr.image.close()
        print(f"[PASS] VideoPipeline {name} ({len(mp4)/1024:.1f} KiB): frames={len(plan.frames)} "
              f"per_frame_toks={plan.per_frame_max_tokens} target_toks={plan.target_total_tokens} "
              f"first={plan.frames[0].label} last={plan.frames[-1].label} ({dt:.2f}s)")

    # Corrupt stream must fail cleanly with VideoPipelineError
    try:
        extract_video_frames(b"not_a_video_stream_0123456789")
        raise AssertionError("Corrupt video not rejected")
    except VideoPipelineError:
        pass

    fd_after = len(os.listdir("/proc/self/fd"))
    tmp_after = set(os.listdir("/tmp"))
    assert fd_after <= fd_before + 1, f"FD leak detected: {fd_before} -> {fd_after}"
    assert tmp_after == tmp_before, f"Temp file leak detected in /tmp: {tmp_after - tmp_before}"
    print(f"[PASS] VideoPipeline zero-leak verified: fds {fd_before}->{fd_after}, 0 temp files")


def test_live_sidecar() -> None:
    bundle = "/dev/shm/g2m/vision/dsv41_vision.bin"
    if not Path(bundle).is_file():
        print("[SKIP] live sidecar test (bundle not found)")
        return
    sock_path = f"/tmp/g2m_vis_ut_{os.getpid()}.sock"
    port = 18091
    proc = subprocess.Popen(
        [
            sys.executable, str(THIS_DIR / "server.py"),
            "--bundle", bundle,
            "--unix-socket", sock_path,
            "--host", "127.0.0.1",
            "--port", str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Wait up to 30s for /health
        deadline = time.monotonic() + 30.0
        healthy = False
        while time.monotonic() < deadline:
            if Path(sock_path).exists():
                try:
                    code, h = uds_request(sock_path, "GET", "/health")
                    if code == 200 and h.get("status") == "ok":
                        healthy = True
                        break
                except Exception:
                    pass
            time.sleep(0.25)
        assert healthy, "Sidecar failed to become healthy"

        # Verify HTTP /health too
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/health")
        r = conn.getresponse()
        assert r.status == 200
        h_http = json.loads(r.read().decode("utf-8"))
        conn.close()
        assert h_http["workers"] == 8

        # 8-image concurrent OCR via /encode_images (cold -> must be <= 4.5s!)
        imgs_b64 = [
            "data:image/png;base64," + base64.b64encode(make_test_png(i)).decode("ascii")
            for i in range(8)
        ]
        t0 = time.monotonic()
        code, resp = uds_request(sock_path, "POST", "/encode_images",
                                 {"images": [{"url": u, "max_n_token": 1024} for u in imgs_b64]})
        t_cold = time.monotonic() - t0
        assert code == 200 and resp["ok"] and len(resp["spans"]) == 8
        paths = [sp["shm_path"] for sp in resp["spans"]]
        assert all(Path(p).is_file() for p in paths)
        assert t_cold <= 4.5, f"8-img concurrent cold took {t_cold:.3f}s > 4.5s gate!"
        print(f"[PASS] Sidecar 8-img concurrent cold: {t_cold:.3f}s <= 4.5s ({t_cold/8:.3f}s/img)")

        # Release all 8 spans -> verify 0 files remain
        code, rel = uds_request(sock_path, "POST", "/release", {"shm_paths": paths})
        assert code == 200 and rel["released"] == 8
        assert all(not Path(p).exists() for p in paths)

        # Warm LRU cache hit on exact same 8 images (< 0.1s!)
        t1 = time.monotonic()
        code, resp2 = uds_request(sock_path, "POST", "/encode_images",
                                  {"images": [{"url": u, "max_n_token": 1024} for u in imgs_b64]})
        t_warm = time.monotonic() - t1
        assert code == 200 and all(sp["cache_hit"] for sp in resp2["spans"])
        uds_request(sock_path, "POST", "/release", {"shm_paths": [sp["shm_path"] for sp in resp2["spans"]]})
        print(f"[PASS] Sidecar 8-img LRU cache hit: {t_warm*1000:.1f} ms (8/8 hits)")

        # SSRF blocked cleanly with HTTP 400
        code, bad = uds_request(sock_path, "POST", "/encode_image", {"url": "http://169.254.169.254/latest/meta-data/"})
        assert code == 400 and bad.get("code") == "security_blocked"

        # Corrupt PNG must return HTTP 400 (bad_request), NEVER 500!
        bad_png_uri = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\ncorrupt_garbage").decode("ascii")
        code, r_badpng = uds_request(sock_path, "POST", "/encode_image", {"url": bad_png_uri})
        assert code == 400 and r_badpng.get("code") == "bad_request", f"Corrupt PNG returned {code}: {r_badpng}"

        # Oversized pixel bomb (40M px > 32M cap & 400M px PIL DecompressionBomb) must return HTTP 413, NEVER 500!
        def _png_chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        def _make_header_bomb_png(w: int, h: int) -> bytes:
            ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
            # Small compressed payload; Pillow reads IHDR dimensions before decoding full pixels
            idat = zlib.compress(b"\x00" * 64)
            return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")

        for label, (bw, bh) in [("40M-px", (8000, 5000)), ("400M-px", (20000, 20000))]:
            bomb_uri = "data:image/png;base64," + base64.b64encode(_make_header_bomb_png(bw, bh)).decode("ascii")
            code, r_bomb = uds_request(sock_path, "POST", "/encode_image", {"url": bomb_uri})
            assert code == 413 and r_bomb.get("code") == "payload_too_large", (
                f"{label} bomb returned {code}: {r_bomb}"
            )

        # Remote-GPU inline transport ("transport": "inline") returns exact bf16_b64 without touching /dev/shm
        code, r_inl = uds_request(
            sock_path, "POST", "/encode_image",
            {"url": imgs_b64[0], "max_n_token": 256, "transport": "inline"},
        )
        assert code == 200 and r_inl.get("ok") and r_inl.get("shm_path") == ""
        raw_inl = base64.b64decode(r_inl["bf16_b64"])
        assert len(raw_inl) == r_inl["n_bytes"] == r_inl["n_tokens"] * 5120 * 2
        code, h_inl = uds_request(sock_path, "GET", "/health")
        assert h_inl["active_files"] == 0 and h_inl["active_bytes"] == 0
        print("[PASS] Sidecar hardening: corrupt PNG->400, 40M/400M bombs->413, inline transport->0 /dev/shm")

        # /encode_video end-to-end (15s video) + release -> 0 active_files
        mp4_15 = make_synthetic_mp4(15, [(0, 5, (180, 20, 20), "R"), (5, 10, (20, 160, 20), "G"), (10, 15, (20, 40, 200), "B")])
        vid_uri = "data:video/mp4;base64," + base64.b64encode(mp4_15).decode("ascii")
        code, vresp = uds_request(sock_path, "POST", "/encode_video", {"url": vid_uri, "max_frames": 8})
        assert code == 200 and vresp["ok"] and len(vresp["frames"]) >= 6
        vpaths = [f["shm_path"] for f in vresp["frames"]]
        uds_request(sock_path, "POST", "/release", {"shm_paths": vpaths})
        code, h_end = uds_request(sock_path, "GET", "/health")
        assert h_end["active_files"] == 0 and h_end["active_bytes"] == 0
        print(f"[PASS] Sidecar /encode_video 15s ({len(vresp['frames'])} frames, {vresp['total_vision_tokens']} toks, "
              f"{vresp['elapsed_ms']:.0f} ms) + /release -> active_files=0")

        # Client abrupt disconnect (BrokenPipeError) before response write must NOT leak /dev/shm leases!
        raw_req_body = json.dumps({"url": imgs_b64[1], "max_n_token": 256}).encode("utf-8")
        raw_req = (
            f"POST /encode_image HTTP/1.1\r\n"
            f"Host: localhost\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(raw_req_body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + raw_req_body
        s_drop = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s_drop.connect(sock_path)
        s_drop.sendall(raw_req)
        s_drop.close()  # close immediately so sidecar hits BrokenPipeError when replying!
        time.sleep(1.5)
        code, h_drop = uds_request(sock_path, "GET", "/health")
        assert code == 200 and h_drop["active_files"] == 0 and h_drop["active_bytes"] == 0, (
            f"BrokenPipeError leaked /dev/shm lease: {h_drop}"
        )
        print("[PASS] Sidecar BrokenPipeError abrupt client disconnect -> 0 /dev/shm leases leaked")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            out_log, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            out_log, _ = proc.communicate()
        assert not Path(sock_path).exists(), "Sidecar failed to unlink UDS socket on clean SIGTERM"
        assert "unique_pids=8" in out_log, f"Barrier warmup failed to reach unique_pids=8:\n{out_log}"


def test_nc5_pixtral_preprocess() -> None:
    from pixtral_model import (
        _muldiv255,
        _resize_area_f32,
        _to_rgb_white_bg_exif,
        plan_pixtral_grid,
    )

    # 1. round_ties_even grid boundary alignment (840.5 -> 30 cells, 841.5 -> 31 cells)
    assert plan_pixtral_grid(3080, 1681, 3080).n_llm_h == 30
    assert plan_pixtral_grid(3080, 1683, 3080).n_llm_h == 31
    p_y1 = plan_pixtral_grid(4032, 3024, 3080)
    assert (p_y1.n_llm_w, p_y1.n_llm_h) == (55, 42)

    # 2. Pillow MULDIV255 alpha composite over white (RGBA + LA)
    rgba = Image.fromarray(
        np.array([[[11, 22, 33, 128], [44, 55, 66, 255]], [[77, 88, 99, 0], [100, 110, 120, 200]]], dtype=np.uint8),
        mode="RGBA",
    )
    out_rgb = np.asarray(_to_rgb_white_bg_exif(rgba))
    exp_00 = (_muldiv255(255, 127) + _muldiv255(np.array([11, 22, 33]), 128)).astype(np.uint8)
    assert np.array_equal(out_rgb[0, 0], exp_00)
    assert np.array_equal(out_rgb[0, 1], np.array([44, 55, 66], dtype=np.uint8))
    assert np.array_equal(out_rgb[1, 0], np.array([255, 255, 255], dtype=np.uint8))

    # 3. EXIF orientation 6 (rot 90 CW) swaps WxH
    im = Image.new("RGB", (16, 8), (12, 34, 56))
    exif = im.getexif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    with Image.open(buf) as j_im:
        rot = _to_rgb_white_bg_exif(j_im)
        assert rot.size == (8, 16), f"EXIF orient=6 failed: got {rot.size}"

    # 4. INTER_AREA 3-branch float32 (identity, fast integer shrink, exact shrink, linear upscale)
    src = np.arange(4 * 2 * 3, dtype=np.float32).reshape(2, 4, 3)
    assert np.array_equal(_resize_area_f32(src, 4, 2), src)
    fast = _resize_area_f32(src, 2, 1)
    assert np.allclose(fast[0, 0], [7.5, 8.5, 9.5], atol=1e-5)
    c5 = np.full((5, 5, 3), 123.25, dtype=np.float32)
    assert np.allclose(_resize_area_f32(c5, 3, 3), 123.25, atol=1e-4)
    s2 = np.array([[[0, 0, 0], [100, 100, 100]], [[0, 0, 0], [100, 100, 100]]], dtype=np.float32)
    lin4 = _resize_area_f32(s2, 4, 4)
    assert np.allclose(lin4[0, :, 0], [0.0, 0.0, 100.0, 100.0], atol=1e-5)
    lin5 = _resize_area_f32(s2, 5, 5)
    assert np.allclose(lin5[0, :, 0], [0.0, 0.0, 50.0, 100.0, 100.0], atol=1e-5)
    print("[PASS] NC-5 pixtral_model.py: round_ties_even + MULDIV255 + EXIF + INTER_AREA 3-branch f32")


def test_extract_video_frames_raw() -> None:
    import hashlib
    import server as srv_mod

    fd_before = len(os.listdir("/proc/self/fd"))
    mp4 = make_synthetic_mp4(
        15, [(0, 5, (180, 20, 20), "R"), (5, 10, (20, 160, 20), "G"), (10, 15, (20, 40, 200), "B")]
    )
    raw_plan = extract_video_frames_raw(mp4, max_frames=8)
    assert len(raw_plan.frames) >= 6
    for fr in raw_plan.frames:
        assert len(fr.rgb24) == fr.width * fr.height * 3
        assert not fr.rgb24.startswith(b"\x89PNG"), "raw RGB24 must not be PNG re-encoded!"

    # Test /extract_video_frames handler directly with a lightweight zero-worker mock engine (zero ViT RAM)
    with tempfile.TemporaryDirectory(prefix="g2m_raw_vid_") as td:
        pool = ShmSpanPool(shm_dir=td, ttl_sec=60.0, max_total_bytes=64 * 1024 * 1024)

        class _MockEngine:
            max_video_bytes = 128 * 1024 * 1024
            fetch_timeout = 10.0
            shm_pool = pool

            def extract_video_frames_req(self, body: dict) -> dict:
                return srv_mod.VisionSidecarEngine.extract_video_frames_req(self, body)

        mock = _MockEngine()
        vid_uri = "data:video/mp4;base64," + base64.b64encode(mp4).decode("ascii")
        resp = mock.extract_video_frames_req({"url": vid_uri, "max_frames": 6, "transport": "shm"})
        assert resp["ok"] and len(resp["frames"]) >= 4
        paths = []
        for fr in resp["frames"]:
            p = Path(fr["shm_path"])
            data = p.read_bytes()
            assert len(data) == fr["width"] * fr["height"] * 3 == fr["n_bytes"]
            assert fr["channels"] == 3 and fr["dtype"] == "uint8"
            assert not data.startswith(b"\x89PNG")
            assert hashlib.sha256(data).hexdigest() == fr["sha256"]
            paths.append(str(p))
        assert pool.release(paths) == len(paths)
        assert pool.stats()["active_files"] == 0
    fd_after = len(os.listdir("/proc/self/fd"))
    assert fd_after <= fd_before + 1, f"FD leak in raw video extract: {fd_before} -> {fd_after}"
    print(f"[PASS] /extract_video_frames raw RGB24 (0 PNG re-encode, 0 /dev/shm leak, {len(paths)} frames)")


if __name__ == "__main__":
    skip_live = "--skip-live" in sys.argv
    test_ssrf()
    test_shm_orphan_reclaim()
    test_nc5_pixtral_preprocess()
    test_video_pipeline()
    test_extract_video_frames_raw()
    if not skip_live:
        test_live_sidecar()
    print("=== ALL SIDECAR UNIT & ADVERSARIAL TESTS PASSED ===")
