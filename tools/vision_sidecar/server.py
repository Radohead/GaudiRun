#!/usr/bin/env python3
"""Production Multi-Backend DeepSeek-V4.1-Flash Vision & Video Sidecar (Phase 9A-M2/M3).

Features:
  - Simultaneous Unix Domain Socket (`--unix-socket`) + HTTP (`--host`/`--port`) servers.
  - Zero-copy BF16 span transfer via `/dev/shm/g2m_vis_<pid>_<seq>.bin` with dead-PID orphan
    sweep, TTL auto-reclamation, atomic partial-failure rollback, and explicit `/release`.
  - SHA-256 embedding LRU cache (`--cache-mb`).
  - Dual Xeon 8375C AVX-512 symmetric dual-socket 8-worker pool (default
    `32-39,40-47,48-55,56-63,96-103,104-111,112-119,120-127`, `nice +10`, strictly disjoint from
    HPU cores `0..31` and `64..95` -> single-wave 8-img concurrent OCR ~3.85s, E2E <= 4.5s).
  - Configurable `--backend local-cpu | spare-hpu`.
  - Strict SSRF defense + bounded in-memory PyAV video frame extraction (0 temp files).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import multiprocessing as mp
import os
import signal
import socket
import socketserver
import struct
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, List, Tuple

# Ensure sibling modules resolve cleanly regardless of working directory
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from PIL import Image as _PILImage, UnidentifiedImageError  # noqa: E402
from security import SecurityError, decode_media_url  # noqa: E402
from shm_pool import ShmSpanPool  # noqa: E402
from video_pipeline import (  # noqa: E402
    MAX_VIDEO_BYTES,
    MAX_VIDEO_DURATION_SEC,
    MAX_VIDEO_FRAMES,
    VideoPipelineError,
    extract_video_frames,
    extract_video_frames_raw,
)
from pixtral_model import (  # noqa: E402
    PIXTRAL_MAX_TOKENS_CAP,
    PixtralVisionEncoder,
)
from vision_model import (  # noqa: E402
    VISION_DEFAULT_MAX_TOKENS,
    VISION_MIN_PIXELS,
    DeepSeekVisionEncoder,
)

MAX_JSON_BODY_BYTES = 180 * 1024 * 1024  # allows up to 128 MiB video in base64 JSON
MAX_IMAGES_PER_REQ = 64


# ---------- Core-pinning parser ----------
def auto_core_groups(avail_cores: List[int] | None = None) -> List[List[int]]:
    """Builds balanced worker CPU core groups from the host's available CPUs.

    On a standard 128-core dual-socket node (cores 0..127), preserves the optimal
    disjoint 8x8 upper-half layout (`32-63, 96-127`) away from HPU serving cores.
    On smaller or cpuset-constrained hosts, partitions the upper half (or all cores
    when <= 15) into up to 8 balanced groups without referencing nonexistent CPUs.
    """
    if avail_cores is None:
        if hasattr(os, "sched_getaffinity"):
            avail = sorted(os.sched_getaffinity(0))
        else:
            avail = list(range(os.cpu_count() or 8))
    else:
        avail = sorted(set(int(c) for c in avail_cores))
    if not avail:
        avail = [0]
    if len(avail) == 128 and avail[0] == 0 and avail[-1] == 127:
        return [
            list(range(32, 40)), list(range(40, 48)), list(range(48, 56)), list(range(56, 64)),
            list(range(96, 104)), list(range(104, 112)), list(range(112, 120)), list(range(120, 128)),
        ]
    pool = avail[len(avail) // 2:] if len(avail) >= 16 else avail
    n_workers = min(8, max(1, len(pool) // 4))
    groups: List[List[int]] = []
    q, rem = divmod(len(pool), n_workers)
    off = 0
    for i in range(n_workers):
        sz = q + (1 if i < rem else 0)
        groups.append(pool[off:off + sz])
        off += sz
    return groups


def parse_core_groups(spec: str, avail_cores: List[int] | None = None) -> List[List[int]]:
    """Parses 'auto' or e.g. '32-62:2,64-94:2,96-126:2' into per-worker core ID lists."""
    if spec.strip().lower() in ("", "auto"):
        return auto_core_groups(avail_cores)
    groups: List[List[int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        cores: List[int] = []
        for token in part.split("+"):
            token = token.strip()
            if "-" in token:
                rng, _, step_s = token.partition(":")
                lo_s, _, hi_s = rng.partition("-")
                lo, hi = int(lo_s), int(hi_s)
                step = int(step_s) if step_s else 1
                cores.extend(range(lo, hi + 1, step))
            else:
                cores.append(int(token))
        if cores:
            groups.append(cores)
    if not groups:
        raise ValueError(f"Empty --core-groups spec: {spec!r}")
    return groups


# ---------- Bundle arch detection (G2MV0001 header only, no tensor payload) ----------
def peek_bundle_meta(bundle_path: str) -> dict:
    """Reads only the G2MV0001 JSON header to detect `arch` + `llm_hidden_dim`.

    Defaults to the DeepSeek-V4.1 layout (`dsv41`, 5120) so legacy bundles stay 100% compatible.
    """
    meta: dict = {}
    try:
        with open(bundle_path, "rb") as f:
            if f.read(8) == b"G2MV0001":
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                meta = hdr.get("__metadata__") or {}
    except Exception:
        meta = {}
    return {
        "arch": str(meta.get("arch", "dsv41")),
        "llm_hidden_dim": int(meta.get("llm_hidden_dim", 5120)),
    }


# ---------- Spawned AVX-512 worker process state ----------
_W_ENCODER: DeepSeekVisionEncoder | PixtralVisionEncoder | None = None
_W_CORES: List[int] = []
_W_BARRIER: Any = None


def _worker_init(core_queue: Any, warmup_barrier: Any, bundle_path: str, compute_dtype: str) -> None:
    global _W_ENCODER, _W_CORES, _W_BARRIER
    _W_BARRIER = warmup_barrier
    # Ignore SIGINT in workers; parent handles graceful shutdown
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cores: List[int] = core_queue.get()
    _W_CORES = list(cores)
    n_threads = max(1, len(cores))

    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, set(cores))
        except OSError:
            pass
    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass

    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    # CRITICAL 9A-M0 finding: NEVER set OMP_WAIT_POLICY=PASSIVE or GOMP_SPINCOUNT=0!
    os.environ.pop("OMP_WAIT_POLICY", None)
    os.environ.pop("GOMP_SPINCOUNT", None)
    os.environ.pop("KMP_BLOCKTIME", None)

    import torch
    torch.set_num_threads(n_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    arch = peek_bundle_meta(bundle_path)["arch"]
    if arch == "mistral5_pixtral":
        _W_ENCODER = PixtralVisionEncoder(bundle_path, compute_dtype=compute_dtype, device="cpu")
    else:
        _W_ENCODER = DeepSeekVisionEncoder(bundle_path, compute_dtype=compute_dtype, device="cpu")
    # Warm up the exact M=256 MKL AVX-512 GEMM chunk, all OpenMP threads, and FLASH SDPA before first burst
    try:
        from PIL import Image as _PILImage
        _warm_buf = io.BytesIO()
        if arch == "mistral5_pixtral":
            # Tiny 112x112 (4x4 LLM cells = 20 tokens) warmup keeps Pixtral startup fast
            _PILImage.new("RGB", (112, 112), (128, 128, 128)).save(_warm_buf, format="PNG")
            _W_ENCODER.encode_image_bytes(_warm_buf.getvalue(), max_n_token=64, min_pixels=0)
        else:
            _PILImage.new("RGB", (252, 252), (128, 128, 128)).save(_warm_buf, format="PNG")
            _W_ENCODER.encode_image_bytes(_warm_buf.getvalue(), max_n_token=64, min_pixels=252 * 252)
    except Exception:
        pass


def _worker_warmup_barrier() -> int:
    """True multiprocessing.Barrier ensures ALL N distinct workers finish _worker_init eagerly."""
    if _W_BARRIER is not None:
        _W_BARRIER.wait(timeout=120.0)
    return os.getpid()


def _worker_encode_image(raw_bytes: bytes, max_n_token: int) -> Tuple[bytes, int, int, int, str]:
    """Worker entrypoint: decodes + encodes 1 image into raw BF16 bytes + metadata."""
    assert _W_ENCODER is not None
    import torch
    if isinstance(_W_ENCODER, PixtralVisionEncoder):
        # Pixtral has no min-pixel floor (never upscales small images)
        min_px = 0
    else:
        # When max_n_token is small (e.g. video frames at 192..448 tokens), scale min_pixels softly
        min_px = VISION_MIN_PIXELS if max_n_token >= 512 else min(VISION_MIN_PIXELS, max_n_token * 14 * 14 * 4)
    span_bf16, plan, span_sha256 = _W_ENCODER.encode_image_bytes(
        raw_bytes, max_n_token=max_n_token, min_pixels=min_px
    )
    raw_out = span_bf16.contiguous().view(torch.uint16).numpy().tobytes()
    return raw_out, int(plan.n_tokens), int(plan.n_llm_h), int(plan.n_llm_w), span_sha256


# ---------- Thread-safe byte-budgeted SHA-256 embedding LRU cache ----------
class EmbeddingLruCache:
    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._od: OrderedDict[Tuple[str, int], Tuple[bytes, int, int, int, str]] = OrderedDict()
        self._cur_bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: Tuple[str, int]) -> Tuple[bytes, int, int, int, str] | None:
        if self.max_bytes <= 0:
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            val = self._od.get(key)
            if val is None:
                self.misses += 1
                return None
            self._od.move_to_end(key)
            self.hits += 1
            return val

    def put(self, key: Tuple[str, int], val: Tuple[bytes, int, int, int, str]) -> None:
        if self.max_bytes <= 0:
            return
        sz = len(val[0])
        if sz > self.max_bytes:
            return
        with self._lock:
            old = self._od.pop(key, None)
            if old is not None:
                self._cur_bytes -= len(old[0])
            while self._od and (self._cur_bytes + sz > self.max_bytes):
                _, ev = self._od.popitem(last=False)
                self._cur_bytes -= len(ev[0])
            self._od[key] = val
            self._cur_bytes += sz

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "cache_entries": len(self._od),
                "cache_bytes": self._cur_bytes,
                "cache_hits": self.hits,
                "cache_misses": self.misses,
            }


# ---------- Core Sidecar Engine ----------
class VisionSidecarEngine:
    def __init__(self, args: argparse.Namespace):
        self.backend = args.backend
        self.bundle_path = args.bundle
        _bmeta = peek_bundle_meta(self.bundle_path)
        self.arch = _bmeta["arch"]
        self.hidden_dim = _bmeta["llm_hidden_dim"]
        self.compute_dtype = args.dtype or ("bf16" if args.backend in ("spare-hpu", "remote-gpu") else "fp32")
        self.device = args.device or (
            "hpu" if args.backend == "spare-hpu" else ("cuda" if args.backend == "remote-gpu" else "cpu")
        )
        self.max_image_bytes = int(args.max_image_mb) * 1024 * 1024
        self.max_video_bytes = min(MAX_VIDEO_BYTES, int(args.max_video_mb) * 1024 * 1024)
        self.fetch_timeout = float(args.fetch_timeout)
        self.shm_pool = ShmSpanPool(
            shm_dir=args.shm_dir,
            ttl_sec=float(args.shm_ttl),
            max_total_bytes=int(args.shm_cap_mb) * 1024 * 1024,
        )
        self.cache = EmbeddingLruCache(max_bytes=int(args.cache_mb) * 1024 * 1024)
        self._stats_lock = threading.Lock()
        self.images_encoded = 0
        self.videos_encoded = 0

        self._pool: concurrent.futures.ProcessPoolExecutor | None = None
        self._local_enc: DeepSeekVisionEncoder | PixtralVisionEncoder | None = None
        self._local_enc_lock = threading.Lock()
        self.core_groups: List[List[int]] = []

        t0 = time.monotonic()
        if self.backend == "local-cpu":
            self.core_groups = parse_core_groups(args.core_groups)
            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            for grp in self.core_groups:
                q.put(grp)
            n_w = len(self.core_groups)
            barrier = ctx.Barrier(n_w)
            self._pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=n_w,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(q, barrier, self.bundle_path, self.compute_dtype),
            )
            # True Barrier warm-up: force ALL N distinct workers to spawn, pin, prepack & warm up BEFORE /health!
            warm_futs = [self._pool.submit(_worker_warmup_barrier) for _ in range(n_w)]
            pids = [f.result() for f in warm_futs]
            uniq_pids = sorted(set(pids))
            print(
                f"[vision_sidecar] local-cpu pool ready in {time.monotonic() - t0:.2f}s | "
                f"arch={self.arch} hidden_dim={self.hidden_dim} "
                f"workers={n_w} unique_pids={len(uniq_pids)} pids={uniq_pids} dtype={self.compute_dtype} "
                f"core_groups={self.core_groups}",
                flush=True,
            )
        elif self.backend == "remote-gpu":
            # Remote CUDA GPU vision worker (serves BF16 via inline HTTP transport)
            try:
                import torch
                dev_str = self.device if self.device.startswith("cuda") else "cuda"
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is not available on this host")
                enc_cls = (
                    PixtralVisionEncoder if self.arch == "mistral5_pixtral" else DeepSeekVisionEncoder
                )
                self._local_enc = enc_cls(
                    self.bundle_path, compute_dtype=self.compute_dtype, device=dev_str
                )
                print(
                    f"[vision_sidecar] remote-gpu encoder ready in {time.monotonic() - t0:.2f}s on {dev_str} "
                    f"(arch={self.arch} dtype={self.compute_dtype})",
                    flush=True,
                )
            except Exception as exc:
                raise RuntimeError(f"Failed to initialize remote-gpu backend on {self.device}: {exc}") from exc
        elif self.backend == "spare-hpu":
            # Optional 4-card spare-HPU mode (loads BF16 ViT onto spare HPU card if habana torch is available)
            try:
                import habana_frameworks.torch.core as htcore  # noqa: F401
                dev_str = self.device if self.device.startswith("hpu") else "hpu"
                enc_cls = (
                    PixtralVisionEncoder if self.arch == "mistral5_pixtral" else DeepSeekVisionEncoder
                )
                self._local_enc = enc_cls(
                    self.bundle_path, compute_dtype="bf16", device=dev_str
                )
                print(
                    f"[vision_sidecar] spare-hpu encoder ready in {time.monotonic() - t0:.2f}s on {dev_str} "
                    f"(arch={self.arch})",
                    flush=True,
                )
            except Exception as exc:
                raise RuntimeError(f"Failed to initialize spare-hpu backend on {self.device}: {exc}") from exc
        else:
            raise ValueError(f"Unsupported --backend: {self.backend!r}")

        # Periodic background TTL/orphan reaper (15s cadence)
        self._stop_evt = threading.Event()
        self._reaper = threading.Thread(target=self._reaper_loop, name="shm-reaper", daemon=True)
        self._reaper.start()

    def _reaper_loop(self) -> None:
        while not self._stop_evt.wait(15.0):
            try:
                self.shm_pool.reclaim_orphans()
            except Exception:
                pass

    def shutdown(self) -> None:
        self._stop_evt.set()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        removed = self.shm_pool.cleanup_all()
        print(f"[vision_sidecar] clean shutdown: unlinked {removed} /dev/shm spans", flush=True)

    def _encode_batch_raw(self, items: List[Tuple[bytes, int]], transport: str = "shm") -> List[dict[str, Any]]:
        """Encodes a list of (raw_image_bytes, max_n_token) with LRU cache + concurrent worker pool.
        When transport == 'shm' (local UDS/loopback), writes spans to /dev/shm with atomic rollback.
        When transport == 'inline' (remote-gpu over TCP/HTTP), returns base64-encoded BF16 spans directly.
        """
        if transport not in ("shm", "inline"):
            raise ValueError(f"Unsupported transport={transport!r} (expected 'shm' or 'inline')")
        t0 = time.monotonic()
        n = len(items)
        results: List[Tuple[bytes, int, int, int, str, bool] | None] = [None] * n
        miss_indices: List[int] = []
        miss_keys: List[Tuple[str, int]] = []

        for idx, (raw, max_tok) in enumerate(items):
            raw_sha = hashlib.sha256(raw).hexdigest()
            key = (raw_sha, int(max_tok))
            cached = self.cache.get(key)
            if cached is not None:
                results[idx] = (*cached, True)
            else:
                miss_indices.append(idx)
                miss_keys.append(key)

        if miss_indices:
            if self._pool is not None:
                futs = [
                    self._pool.submit(_worker_encode_image, items[i][0], int(items[i][1]))
                    for i in miss_indices
                ]
                for idx, key, fut in zip(miss_indices, miss_keys, futs):
                    val = fut.result()
                    self.cache.put(key, val)
                    results[idx] = (*val, False)
            else:
                assert self._local_enc is not None
                import torch
                with self._local_enc_lock:
                    for idx, key in zip(miss_indices, miss_keys):
                        raw, max_tok = items[idx]
                        if isinstance(self._local_enc, PixtralVisionEncoder):
                            min_px = 0
                        else:
                            min_px = VISION_MIN_PIXELS if max_tok >= 512 else min(VISION_MIN_PIXELS, max_tok * 14 * 14 * 4)
                        span_bf16, plan, span_sha = self._local_enc.encode_image_bytes(
                            raw, max_n_token=int(max_tok), min_pixels=min_px
                        )
                        val = (
                            span_bf16.contiguous().view(torch.uint16).numpy().tobytes(),
                            int(plan.n_tokens),
                            int(plan.n_llm_h),
                            int(plan.n_llm_w),
                            span_sha,
                        )
                        self.cache.put(key, val)
                        results[idx] = (*val, False)

        if transport == "inline":
            out_spans: List[dict[str, Any]] = []
            for item_res in results:
                assert item_res is not None
                raw_bf16, n_toks, nh, nw, span_sha, is_hit = item_res
                out_spans.append({
                    "n_tokens": n_toks,
                    "n_bytes": len(raw_bf16),
                    "n_llm_h": nh,
                    "n_llm_w": nw,
                    "sha256": span_sha,
                    "shm_path": "",
                    "bf16_b64": base64.b64encode(raw_bf16).decode("ascii"),
                    "cache_hit": is_hit,
                })
        else:
            # Write all BF16 spans into /dev/shm atomically; rollback all if any write fails!
            written_paths: List[str] = []
            out_spans = []
            try:
                for item_res in results:
                    assert item_res is not None
                    raw_bf16, n_toks, nh, nw, span_sha, is_hit = item_res
                    shm_path, n_bytes = self.shm_pool.write_span(raw_bf16)
                    written_paths.append(shm_path)
                    out_spans.append({
                        "n_tokens": n_toks,
                        "n_bytes": n_bytes,
                        "n_llm_h": nh,
                        "n_llm_w": nw,
                        "sha256": span_sha,
                        "shm_path": shm_path,
                        "cache_hit": is_hit,
                    })
            except Exception:
                if written_paths:
                    self.shm_pool.release(written_paths)
                raise

        with self._stats_lock:
            self.images_encoded += n
        _ = t0
        return out_spans

    def encode_images_req(self, specs: List[dict[str, Any]], transport: str = "shm") -> dict[str, Any]:
        if not isinstance(specs, list) or not specs:
            raise ValueError("'images' must be a non-empty list")
        if len(specs) > MAX_IMAGES_PER_REQ:
            raise ValueError(f"Too many images in one request ({len(specs)} > {MAX_IMAGES_PER_REQ})")
        t0 = time.monotonic()
        # Pixtral supports the full 55x55 grid (55 * 56 = 3080 tokens); DSV4.1 keeps the 2048 cap
        max_tok_cap = PIXTRAL_MAX_TOKENS_CAP if self.arch == "mistral5_pixtral" else 2048
        decoded: List[Tuple[bytes, int]] = []
        for sp in specs:
            if not isinstance(sp, dict) or not sp.get("url"):
                raise ValueError("Each image entry must provide a non-empty 'url'")
            max_tok = int(sp.get("max_n_token", VISION_DEFAULT_MAX_TOKENS))
            max_tok = max(64, min(max_tok_cap, max_tok))
            raw = decode_media_url(
                str(sp["url"]), expected_kind="image", max_bytes=self.max_image_bytes, timeout_s=self.fetch_timeout
            )
            decoded.append((raw, max_tok))
        spans = self._encode_batch_raw(decoded, transport=transport)
        return {
            "ok": True,
            "spans": spans,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }

    def encode_video_req(self, body: dict[str, Any]) -> dict[str, Any]:
        url = body.get("url")
        if not url:
            raise ValueError("Missing required 'url' field for /encode_video")
        transport = str(body.get("transport", "shm"))
        max_frames = int(body.get("max_frames", 20))
        max_frames = max(1, min(MAX_VIDEO_FRAMES, max_frames))
        target_total_tokens = body.get("target_total_tokens")
        if target_total_tokens is not None:
            target_total_tokens = int(target_total_tokens)

        t0 = time.monotonic()
        raw_video = decode_media_url(
            str(url), expected_kind="video", max_bytes=self.max_video_bytes, timeout_s=max(self.fetch_timeout, 20.0)
        )
        plan = extract_video_frames(
            raw_video,
            max_frames=max_frames,
            target_total_tokens=target_total_tokens,
            max_duration_sec=MAX_VIDEO_DURATION_SEC,
        )
        # Convert extracted PIL RGB frames to fast uncompressed/light PNG bytes in memory for worker pool
        frame_inputs: List[Tuple[bytes, int]] = []
        for fr in plan.frames:
            buf = io.BytesIO()
            fr.image.save(buf, format="PNG", compress_level=1)
            frame_inputs.append((buf.getvalue(), plan.per_frame_max_tokens))
            fr.image.close()

        spans = self._encode_batch_raw(frame_inputs, transport=transport)
        out_frames: List[dict[str, Any]] = []
        total_vis_toks = 0
        for fr, sp in zip(plan.frames, spans):
            total_vis_toks += int(sp["n_tokens"])
            out_frames.append({
                "index": fr.index,
                "timestamp_sec": round(fr.timestamp_sec, 2),
                "label": fr.label,
                "is_scene_cut": bool(fr.is_scene_cut),
                "diff_score": round(fr.diff_score, 4),
                **sp,
            })

        with self._stats_lock:
            self.videos_encoded += 1
        return {
            "ok": True,
            "duration_sec": round(plan.duration_sec, 2),
            "source_fps": round(plan.source_fps, 2),
            "candidates_scanned": plan.total_candidates_scanned,
            "per_frame_max_tokens": plan.per_frame_max_tokens,
            "target_total_tokens": plan.target_total_tokens,
            "total_vision_tokens": total_vis_toks,
            "frames": out_frames,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }

    def extract_video_frames_req(self, body: dict[str, Any]) -> dict[str, Any]:
        """Zero-PNG-reencode frame extraction: writes raw RGB24 bytes directly to /dev/shm."""
        url = body.get("url")
        if not url:
            raise ValueError("Missing required 'url' field for /extract_video_frames")
        transport = str(body.get("transport", "shm"))
        if transport not in ("shm", "inline"):
            raise ValueError(f"Unsupported transport={transport!r} (expected 'shm' or 'inline')")
        max_frames = max(1, min(MAX_VIDEO_FRAMES, int(body.get("max_frames", 20))))
        target_total_tokens = body.get("target_total_tokens")
        if target_total_tokens is not None:
            target_total_tokens = int(target_total_tokens)

        t0 = time.monotonic()
        raw_video = decode_media_url(
            str(url), expected_kind="video", max_bytes=self.max_video_bytes, timeout_s=max(self.fetch_timeout, 20.0)
        )
        plan = extract_video_frames_raw(
            raw_video,
            max_frames=max_frames,
            target_total_tokens=target_total_tokens,
            max_duration_sec=MAX_VIDEO_DURATION_SEC,
        )
        out_frames: List[dict[str, Any]] = []
        written_paths: List[str] = []
        try:
            for fr in plan.frames:
                sha_hex = hashlib.sha256(fr.rgb24).hexdigest()
                meta: dict[str, Any] = {
                    "index": fr.index,
                    "timestamp_sec": round(fr.timestamp_sec, 2),
                    "label": fr.label,
                    "is_scene_cut": bool(fr.is_scene_cut),
                    "diff_score": round(fr.diff_score, 4),
                    "width": fr.width,
                    "height": fr.height,
                    "channels": 3,
                    "dtype": "uint8",
                    "n_bytes": len(fr.rgb24),
                    "sha256": sha_hex,
                }
                if transport == "inline":
                    meta["shm_path"] = ""
                    meta["rgb_b64"] = base64.b64encode(fr.rgb24).decode("ascii")
                else:
                    shm_path, n_bytes = self.shm_pool.write_span(fr.rgb24)
                    written_paths.append(shm_path)
                    meta["shm_path"] = shm_path
                    meta["n_bytes"] = n_bytes
                out_frames.append(meta)
        except Exception:
            if written_paths:
                self.shm_pool.release(written_paths)
            raise

        return {
            "ok": True,
            "duration_sec": round(plan.duration_sec, 2),
            "source_fps": round(plan.source_fps, 2),
            "candidates_scanned": plan.total_candidates_scanned,
            "per_frame_max_tokens": plan.per_frame_max_tokens,
            "target_total_tokens": plan.target_total_tokens,
            "frames": out_frames,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }

    def health(self) -> dict[str, Any]:
        rss_mb = 0.0
        open_fds = 0
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_mb = round(int(line.split()[1]) / 1024.0, 2)
                        break
        except OSError:
            pass
        try:
            open_fds = len(os.listdir("/proc/self/fd"))
        except OSError:
            pass

        with self._stats_lock:
            imgs = self.images_encoded
            vids = self.videos_encoded

        return {
            "status": "ok",
            "pid": os.getpid(),
            "backend": self.backend,
            "arch": self.arch,
            "hidden_dim": self.hidden_dim,
            "device": self.device,
            "dtype": self.compute_dtype,
            "workers": len(self.core_groups) if self.backend == "local-cpu" else 1,
            "core_groups": self.core_groups,
            "images_encoded": imgs,
            "videos_encoded": vids,
            "rss_mb": rss_mb,
            "open_fds": open_fds,
            **self.cache.stats(),
            **self.shm_pool.stats(),
        }


# ---------- HTTP / UDS Request Handler ----------
def _make_handler(engine: VisionSidecarEngine):
    class VisionHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep logs quiet on normal traffic; errors are returned in JSON
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> bool:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        @staticmethod
        def _extract_shm_paths(resp: dict[str, Any]) -> list[str]:
            paths: list[str] = []
            if isinstance(resp.get("shm_path"), str) and resp["shm_path"]:
                paths.append(resp["shm_path"])
            for sp in (resp.get("spans", []) or []) + (resp.get("frames", []) or []):
                if isinstance(sp, dict) and isinstance(sp.get("shm_path"), str) and sp["shm_path"]:
                    paths.append(sp["shm_path"])
            return paths

        def _read_json(self) -> dict[str, Any]:
            cl_hdr = self.headers.get("Content-Length")
            if cl_hdr is None:
                raise ValueError("Missing Content-Length header")
            cl = int(cl_hdr)
            if cl < 0 or cl > MAX_JSON_BODY_BYTES:
                raise OverflowError(f"Request body {cl} B exceeds limit {MAX_JSON_BODY_BYTES} B")
            raw = self.rfile.read(cl) if cl > 0 else b"{}"
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object")
            return obj

        def do_GET(self) -> None:
            if self.path.split("?")[0] == "/health":
                self._send_json(200, engine.health())
                return
            self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            route = self.path.split("?")[0]
            try:
                body = self._read_json()
                if route == "/encode_image":
                    transport = str(body.get("transport", "shm"))
                    resp = engine.encode_images_req([body], transport=transport)
                    span = resp["spans"][0]
                    if not self._send_json(200, {"ok": True, **span, "elapsed_ms": resp["elapsed_ms"]}):
                        paths = self._extract_shm_paths(resp)
                        if paths:
                            engine.shm_pool.release(paths)
                    return
                if route == "/encode_images":
                    transport = str(body.get("transport", "shm"))
                    resp = engine.encode_images_req(body.get("images", []), transport=transport)
                    if not self._send_json(200, resp):
                        paths = self._extract_shm_paths(resp)
                        if paths:
                            engine.shm_pool.release(paths)
                    return
                if route == "/encode_video":
                    resp = engine.encode_video_req(body)
                    if not self._send_json(200, resp):
                        paths = self._extract_shm_paths(resp)
                        if paths:
                            engine.shm_pool.release(paths)
                    return
                if route == "/extract_video_frames":
                    resp = engine.extract_video_frames_req(body)
                    if not self._send_json(200, resp):
                        paths = self._extract_shm_paths(resp)
                        if paths:
                            engine.shm_pool.release(paths)
                    return
                if route == "/release":
                    paths = body.get("shm_paths", [])
                    if not isinstance(paths, list):
                        raise ValueError("'shm_paths' must be a list of strings")
                    n = engine.shm_pool.release([str(p) for p in paths])
                    self._send_json(200, {"ok": True, "released": n})
                    return
                self._send_json(404, {"ok": False, "error": f"unknown route: {route}"})
            except (OverflowError, _PILImage.DecompressionBombError) as exc:
                self._send_json(413, {"ok": False, "code": "payload_too_large", "error": str(exc)})
            except SecurityError as exc:
                msg = str(exc)
                code = 413 if "exceeds limit" in msg or "exceeded limit" in msg else 400
                self._send_json(code, {"ok": False, "code": "security_blocked", "error": msg})
            except (VideoPipelineError, UnidentifiedImageError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"ok": False, "code": "bad_request", "error": str(exc)})
            except MemoryError as exc:
                self._send_json(503, {"ok": False, "code": "shm_exhausted", "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "code": "internal_error", "error": f"{type(exc).__name__}: {exc}"})

    return VisionHandler


class _ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self) -> None:
        super().server_bind()
        self.server_name = "localhost"
        self.server_port = 0


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash Vision & Video Sidecar (Phase 9A)")
    ap.add_argument("--bundle", default="/dev/shm/g2m/vision/dsv41_vision.bin")
    ap.add_argument("--backend", choices=["local-cpu", "remote-gpu", "spare-hpu"], default="local-cpu")
    ap.add_argument("--device", default="", help="cpu, cuda[:N], or hpu[:N] (auto by backend if empty)")
    ap.add_argument("--dtype", choices=["", "fp32", "bf16"], default="")
    ap.add_argument("--core-groups", default="auto",
                    help="Comma-separated CPU core groups per worker, or 'auto' to detect host CPUs (default: auto)")
    ap.add_argument("--unix-socket", default="/tmp/g2m_vision.sock")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--cache-mb", type=int, default=512)
    ap.add_argument("--shm-dir", default="/dev/shm")
    ap.add_argument("--shm-ttl", type=float, default=600.0)
    ap.add_argument("--shm-cap-mb", type=int, default=2048)
    ap.add_argument("--max-image-mb", type=int, default=32)
    ap.add_argument("--max-video-mb", type=int, default=128)
    ap.add_argument("--fetch-timeout", type=float, default=10.0)
    ap.add_argument("--pid-file", default="")
    args = ap.parse_args()

    if args.pid_file:
        Path(args.pid_file).write_text(f"{os.getpid()}\n", encoding="utf-8")

    engine = VisionSidecarEngine(args)
    handler_cls = _make_handler(engine)

    servers: List[Any] = []
    threads: List[threading.Thread] = []
    uds_path = args.unix_socket.strip()

    if uds_path:
        try:
            os.unlink(uds_path)
        except FileNotFoundError:
            pass
        uds_srv = _ThreadingUnixHTTPServer(uds_path, handler_cls)
        os.chmod(uds_path, 0o600)
        servers.append(uds_srv)
        t = threading.Thread(target=uds_srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
        t.start()
        threads.append(t)
        print(f"[vision_sidecar] listening on unix://{uds_path}", flush=True)

    if args.port > 0:
        http_srv = _ReusableThreadingHTTPServer((args.host, args.port), handler_cls)
        servers.append(http_srv)
        t = threading.Thread(target=http_srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
        t.start()
        threads.append(t)
        print(f"[vision_sidecar] listening on http://{args.host}:{args.port}", flush=True)

    if not servers:
        print("[vision_sidecar] ERROR: both --unix-socket and --port are disabled", file=sys.stderr)
        engine.shutdown()
        return 2

    stop_event = threading.Event()

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"[vision_sidecar] received signal {signum}, shutting down...", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        while not stop_event.wait(0.5):
            pass
    finally:
        for srv in servers:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        if uds_path:
            try:
                os.unlink(uds_path)
            except FileNotFoundError:
                pass
        if args.pid_file:
            try:
                os.unlink(args.pid_file)
            except FileNotFoundError:
                pass
        engine.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
