"""In-memory PyAV video demuxing & two-stage smart frame-extraction pipeline (Phase 9A-M3).

Key properties:
  - Pure in-memory decoding (`av.open(io.BytesIO(raw_bytes))`) -> ZERO temp files on disk.
  - Strict container/duration/frame/dimension caps to prevent CPU/RAM DoS.
  - Two-stage smart frame sampling:
      1. Uniform temporal baseline anchors (always covering start & end).
      2. Lightweight 64x36 luma L1 frame-diff scene-change bonus frames with temporal NMS.
  - Dynamic per-frame token budget targeting the 4K-16K LLM sweet spot.
  - Chronological timestamp anchors formatted as `[Frame XX | t=MM:SS.s]`.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import List, Tuple

import av
import numpy as np
from PIL import Image

MAX_VIDEO_BYTES = 128 * 1024 * 1024  # 128 MiB hard cap
MAX_VIDEO_DURATION_SEC = 600.0       # 10 minutes hard cap
MAX_VIDEO_FRAMES = 32                # absolute ceiling per video
MAX_SCAN_CANDIDATES = 144            # bounded candidate scan even for 10-min 60fps videos
MAX_FRAME_DIM = 4096                 # guard against pathological resolution bombs
TARGET_TOTAL_TOKENS_MIN = 4096
TARGET_TOTAL_TOKENS_MAX = 16384


class VideoPipelineError(ValueError):
    """Raised when a video stream violates format, size, duration, or safety limits."""


@dataclass
class ExtractedFrame:
    index: int            # 1-based chronological frame index
    timestamp_sec: float
    label: str            # "[Frame 01 | t=00:00.0]"
    image: Image.Image    # RGB PIL image
    is_scene_cut: bool
    diff_score: float


@dataclass
class ExtractedVideoPlan:
    duration_sec: float
    source_fps: float
    total_candidates_scanned: int
    per_frame_max_tokens: int
    target_total_tokens: int
    frames: List[ExtractedFrame]


@dataclass
class ExtractedRawFrame:
    index: int            # 1-based chronological frame index
    timestamp_sec: float
    label: str            # "[Frame 01 | t=00:00.0]"
    width: int
    height: int
    rgb24: bytes          # contiguous H * W * 3 uint8 RGB bytes (no PNG re-encode)
    is_scene_cut: bool
    diff_score: float


@dataclass
class ExtractedRawVideoPlan:
    duration_sec: float
    source_fps: float
    total_candidates_scanned: int
    per_frame_max_tokens: int
    target_total_tokens: int
    frames: List[ExtractedRawFrame]


def extract_video_frames_raw(
    raw_bytes: bytes,
    max_frames: int = 20,
    target_total_tokens: int | None = None,
    max_duration_sec: float = MAX_VIDEO_DURATION_SEC,
) -> ExtractedRawVideoPlan:
    """Extracts raw RGB24 frame buffers in-memory without PNG re-encoding (for HPU ViT)."""
    plan = extract_video_frames(
        raw_bytes,
        max_frames=max_frames,
        target_total_tokens=target_total_tokens,
        max_duration_sec=max_duration_sec,
    )
    raw_frames: List[ExtractedRawFrame] = []
    for fr in plan.frames:
        rgb = fr.image.convert("RGB") if fr.image.mode != "RGB" else fr.image
        w, h = rgb.size
        buf = rgb.tobytes()
        if rgb is not fr.image:
            rgb.close()
        fr.image.close()
        raw_frames.append(
            ExtractedRawFrame(
                index=fr.index,
                timestamp_sec=fr.timestamp_sec,
                label=fr.label,
                width=w,
                height=h,
                rgb24=buf,
                is_scene_cut=fr.is_scene_cut,
                diff_score=fr.diff_score,
            )
        )
    return ExtractedRawVideoPlan(
        duration_sec=plan.duration_sec,
        source_fps=plan.source_fps,
        total_candidates_scanned=plan.total_candidates_scanned,
        per_frame_max_tokens=plan.per_frame_max_tokens,
        target_total_tokens=plan.target_total_tokens,
        frames=raw_frames,
    )


def format_frame_label(index_1based: int, timestamp_sec: float) -> str:
    t = max(0.0, float(timestamp_sec))
    mins = int(t // 60)
    secs = t - mins * 60.0
    # Avoid rounding to 60.0 (e.g. 59.96 -> 01:00.0)
    secs_r = round(secs, 1)
    if secs_r >= 60.0:
        mins += 1
        secs_r = 0.0
    return f"[Frame {index_1based:02d} | t={mins:02d}:{secs_r:04.1f}]"


def _frame_to_luma_thumb(frame: av.VideoFrame) -> np.ndarray:
    """Fast 64x36 float32 grayscale thumbnail for scene-change L1 scoring."""
    small = frame.reformat(width=64, height=36, format="gray")
    arr = small.to_ndarray()
    return arr.astype(np.float32) * (1.0 / 255.0)


def _frame_to_pil_rgb(frame: av.VideoFrame, max_side: int = 1280) -> Image.Image:
    w, h = frame.width, frame.height
    if w <= 0 or h <= 0 or w > MAX_FRAME_DIM or h > MAX_FRAME_DIM:
        raise VideoPipelineError(f"Invalid or oversized video frame dimensions: {w}x{h}")
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        nw = max(16, int(round(w * scale)) & ~1)
        nh = max(16, int(round(h * scale)) & ~1)
        frame = frame.reformat(width=nw, height=nh, format="rgb24")
        return Image.fromarray(frame.to_ndarray(), mode="RGB")
    return frame.to_image().convert("RGB")


def _default_frame_count(duration_sec: float, max_frames: int) -> int:
    """Chooses a sensible frame count scaling smoothly with video duration."""
    cap = max(1, min(MAX_VIDEO_FRAMES, int(max_frames)))
    if duration_sec <= 2.0:
        return min(cap, 4)
    # 15s -> 10 frames, 60s -> 14 frames, 300s -> 20 frames
    est = int(round(6.0 + 2.3 * math.log2(max(1.0, duration_sec / 4.0))))
    return max(4, min(cap, est))


def compute_per_frame_token_budget(n_frames: int, target_total_tokens: int | None = None) -> Tuple[int, int]:
    """Computes dynamic per-frame max_n_token keeping total video tokens in 4K-16K sweet spot."""
    nf = max(1, int(n_frames))
    if target_total_tokens is None:
        # Scale gently from 4K (short clips) to 12K (long 5-min clips), clamped to [4K, 16K]
        target = max(TARGET_TOTAL_TOKENS_MIN, min(12288, nf * 448))
    else:
        target = max(TARGET_TOTAL_TOKENS_MIN, min(TARGET_TOTAL_TOKENS_MAX, int(target_total_tokens)))
    per_frame = max(128, min(768, target // nf))
    return per_frame, target


def _select_two_stage_indices(timestamps: List[float], thumbs: List[np.ndarray], k: int) -> List[Tuple[int, bool, float]]:
    """Two-stage selection:
      1. Uniform temporal baseline anchors (~60% of budget, always including first & last).
      2. L1 frame-diff scene-change bonus frames (~40% of budget) with temporal NMS.
    Returns chronologically sorted list of (candidate_idx, is_scene_cut, diff_score).
    """
    n = len(timestamps)
    if n == 0:
        return []
    if n <= k:
        diffs = [0.0] + [float(np.mean(np.abs(thumbs[i] - thumbs[i - 1]))) for i in range(1, n)]
        return [(i, diffs[i] > 0.08, diffs[i]) for i in range(n)]

    diffs = [0.0] * n
    for i in range(1, n):
        diffs[i] = float(np.mean(np.abs(thumbs[i] - thumbs[i - 1])))

    # Stage 1: Uniform temporal anchors (~60% of budget, minimum 2 covering endpoints)
    n_uniform = max(2, min(k, int(round(k * 0.60))))
    t0, t1 = timestamps[0], timestamps[-1]
    span = max(1e-6, t1 - t0)
    selected: dict[int, Tuple[bool, float]] = {}

    for u in range(n_uniform):
        target_t = t0 + span * (u / float(max(1, n_uniform - 1)))
        best_i = min(range(n), key=lambda idx: abs(timestamps[idx] - target_t))
        if best_i not in selected:
            selected[best_i] = (False, diffs[best_i])

    # Stage 2: Scene-change bonus frames ranked by L1 thumbnail difference
    n_bonus = k - len(selected)
    if n_bonus > 0:
        min_gap_sec = max(0.35, span / float(k * 2.2))
        ranked = sorted(range(1, n), key=lambda idx: diffs[idx], reverse=True)
        # First pass: strict temporal NMS against already selected frames
        for idx in ranked:
            if len(selected) >= k:
                break
            if idx in selected:
                continue
            t_cand = timestamps[idx]
            if all(abs(t_cand - timestamps[s]) >= min_gap_sec for s in selected):
                selected[idx] = (diffs[idx] >= 0.06, diffs[idx])
        # Fallback pass if video had few distinct timestamps / tight spacing
        if len(selected) < k:
            for idx in ranked:
                if len(selected) >= k:
                    break
                if idx not in selected:
                    selected[idx] = (diffs[idx] >= 0.06, diffs[idx])

    ordered = sorted(selected.keys())
    return [(i, selected[i][0], selected[i][1]) for i in ordered]


def _estimate_duration_and_fps(container: av.container.InputContainer, vstream: av.video.stream.VideoStream) -> Tuple[float, float]:
    fps = 0.0
    if vstream.average_rate is not None and float(vstream.average_rate) > 0:
        fps = float(vstream.average_rate)
    elif vstream.guessed_rate is not None and float(vstream.guessed_rate) > 0:
        fps = float(vstream.guessed_rate)

    dur = 0.0
    if vstream.duration is not None and vstream.time_base is not None:
        dur = float(vstream.duration * vstream.time_base)
    elif container.duration is not None and container.duration > 0:
        dur = float(container.duration) / float(av.time_base)
    elif vstream.frames and vstream.frames > 0 and fps > 0:
        dur = float(vstream.frames) / fps
    return max(0.0, dur), fps


def _decode_frame_at_time(container: av.container.InputContainer, vstream: av.video.stream.VideoStream,
                          target_sec: float, time_base: float, max_walk: int = 90) -> Tuple[float, av.VideoFrame] | None:
    """Seeks near `target_sec` and returns the closest decoded frame at or after target."""
    pts_target = int(max(0.0, target_sec) / time_base)
    try:
        container.seek(pts_target, stream=vstream, any_frame=False, backward=True)
    except Exception:
        return None

    best_frame = None
    best_t = -1.0
    walked = 0
    for frame in container.decode(vstream):
        walked += 1
        t = float(frame.pts * time_base) if frame.pts is not None else target_sec
        best_frame = frame
        best_t = t
        if t >= target_sec - 0.04 or walked >= max_walk:
            break
    if best_frame is None:
        return None
    return best_t, best_frame


def extract_video_frames(
    raw_bytes: bytes,
    max_frames: int = 20,
    target_total_tokens: int | None = None,
    max_duration_sec: float = MAX_VIDEO_DURATION_SEC,
) -> ExtractedVideoPlan:
    """Demuxes video bytes in-memory and extracts chronologically ordered keyframes.

    Guarantees:
      - Zero temporary files written to disk.
      - Container strictly closed in `finally` (zero FD / memory leaks).
      - Bounded decode work regardless of video fps or length.
    """
    if not raw_bytes:
        raise VideoPipelineError("Empty video payload")
    if len(raw_bytes) > MAX_VIDEO_BYTES:
        raise VideoPipelineError(f"Video payload {len(raw_bytes)} B exceeds cap {MAX_VIDEO_BYTES} B")

    bio = io.BytesIO(raw_bytes)
    container = None
    try:
        try:
            container = av.open(bio, mode="r")
        except Exception as exc:
            raise VideoPipelineError(f"Failed to open video container: {exc}") from exc

        if not container.streams.video:
            raise VideoPipelineError("Video container has no video stream")
        vstream = container.streams.video[0]
        vstream.thread_type = "AUTO"
        vstream.thread_count = 2

        if vstream.width > MAX_FRAME_DIM or vstream.height > MAX_FRAME_DIM:
            raise VideoPipelineError(
                f"Video resolution {vstream.width}x{vstream.height} exceeds cap {MAX_FRAME_DIM}"
            )

        time_base = float(vstream.time_base) if vstream.time_base is not None else (1.0 / 1000.0)
        est_dur, fps = _estimate_duration_and_fps(container, vstream)
        if est_dur > max_duration_sec + 1.0:
            raise VideoPipelineError(
                f"Video duration {est_dur:.1f}s exceeds cap {max_duration_sec:.1f}s"
            )

        # ---- Stage 1: Lightweight Candidate Scan (only 64x36 thumbnails kept in RAM) ----
        cand_times: List[float] = []
        cand_thumbs: List[np.ndarray] = []
        cand_seekable = False

        if est_dur >= 25.0:
            # Fast seek-assisted scan for medium/long videos (60s..600s)
            n_probes = min(MAX_SCAN_CANDIDATES, max(36, int(round(est_dur / 2.5))))
            probe_times = [est_dur * (i / float(max(1, n_probes - 1))) for i in range(n_probes)]
            # Avoid seeking past final keyframe on the very last probe
            probe_times[-1] = max(0.0, est_dur - 0.25)
            last_t = -1.0
            for pt in probe_times:
                res = _decode_frame_at_time(container, vstream, pt, time_base, max_walk=45)
                if res is None:
                    continue
                t_actual, fr = res
                if t_actual > max_duration_sec + 1.0:
                    break
                if last_t >= 0.0 and abs(t_actual - last_t) < 0.05:
                    continue
                cand_times.append(t_actual)
                cand_thumbs.append(_frame_to_luma_thumb(fr))
                last_t = t_actual
            if len(cand_times) >= 4:
                cand_seekable = True

        # Sequential fallback (always used for short clips <= 25s or unseekable streams)
        seq_frames_cache: dict[int, Image.Image] = {}
        if not cand_seekable:
            cand_times.clear()
            cand_thumbs.clear()
            try:
                container.seek(0)
            except Exception:
                # Reopen cleanly from BytesIO if stream wasn't seekable
                container.close()
                bio.seek(0)
                container = av.open(bio, mode="r")
                vstream = container.streams.video[0]
                vstream.thread_type = "AUTO"
                vstream.thread_count = 2
                time_base = float(vstream.time_base) if vstream.time_base is not None else (1.0 / 1000.0)

            min_step_sec = max(0.25, (est_dur / float(MAX_SCAN_CANDIDATES)) if est_dur > 0 else 0.25)
            next_accept_t = -1.0
            frame_counter = 0
            for fr in container.decode(vstream):
                if fr.pts is not None:
                    t_cur = float(fr.pts * time_base)
                else:
                    t_cur = frame_counter / (fps if fps > 0 else 25.0)
                frame_counter += 1
                if t_cur > max_duration_sec + 1.0:
                    raise VideoPipelineError(
                        f"Video stream duration exceeded cap {max_duration_sec:.1f}s during scan"
                    )
                if next_accept_t < 0.0 or t_cur >= next_accept_t - 1e-3:
                    idx = len(cand_times)
                    cand_times.append(t_cur)
                    cand_thumbs.append(_frame_to_luma_thumb(fr))
                    # Only cache decoded RGB directly when candidate count is modest (<= 64)
                    if est_dur <= 35.0 and len(cand_times) <= 64:
                        seq_frames_cache[idx] = _frame_to_pil_rgb(fr)
                    next_accept_t = t_cur + min_step_sec
                    if len(cand_times) >= MAX_SCAN_CANDIDATES:
                        break
            if est_dur <= 0.0 and cand_times:
                est_dur = cand_times[-1]

        if not cand_times:
            raise VideoPipelineError("No decodable video frames found")

        actual_dur = max(est_dur, cand_times[-1])
        target_k = _default_frame_count(actual_dur, max_frames=max_frames)
        selected_meta = _select_two_stage_indices(cand_times, cand_thumbs, target_k)

        # ---- Stage 2: Materialize RGB PIL images ONLY for the K selected frames ----
        extracted: List[ExtractedFrame] = []
        if seq_frames_cache and all(idx in seq_frames_cache for idx, _, _ in selected_meta):
            for out_idx, (cand_idx, is_cut, diff_sc) in enumerate(selected_meta, start=1):
                t_sec = cand_times[cand_idx]
                extracted.append(
                    ExtractedFrame(
                        index=out_idx,
                        timestamp_sec=t_sec,
                        label=format_frame_label(out_idx, t_sec),
                        image=seq_frames_cache[cand_idx],
                        is_scene_cut=is_cut,
                        diff_score=diff_sc,
                    )
                )
        else:
            # Re-decode only the selected timestamps via targeted seek (with sequential fallback)
            for out_idx, (cand_idx, is_cut, diff_sc) in enumerate(selected_meta, start=1):
                t_sec = cand_times[cand_idx]
                res = _decode_frame_at_time(container, vstream, t_sec, time_base, max_walk=90)
                if res is not None:
                    t_dec, fr = res
                    extracted.append(
                        ExtractedFrame(
                            index=out_idx,
                            timestamp_sec=t_dec,
                            label=format_frame_label(out_idx, t_dec),
                            image=_frame_to_pil_rgb(fr),
                            is_scene_cut=is_cut,
                            diff_score=diff_sc,
                        )
                    )

            # Rare fallback if seeking failed on any frame: single sequential pass
            if len(extracted) < len(selected_meta):
                extracted.clear()
                container.close()
                bio.seek(0)
                container = av.open(bio, mode="r")
                vstream = container.streams.video[0]
                vstream.thread_type = "AUTO"
                vstream.thread_count = 2
                time_base = float(vstream.time_base) if vstream.time_base is not None else (1.0 / 1000.0)
                want_pos = 0
                frame_counter = 0
                for fr in container.decode(vstream):
                    if want_pos >= len(selected_meta):
                        break
                    t_cur = float(fr.pts * time_base) if fr.pts is not None else (frame_counter / (fps if fps > 0 else 25.0))
                    frame_counter += 1
                    cand_idx, is_cut, diff_sc = selected_meta[want_pos]
                    if t_cur >= cand_times[cand_idx] - 0.04:
                        extracted.append(
                            ExtractedFrame(
                                index=want_pos + 1,
                                timestamp_sec=t_cur,
                                label=format_frame_label(want_pos + 1, t_cur),
                                image=_frame_to_pil_rgb(fr),
                                is_scene_cut=is_cut,
                                diff_score=diff_sc,
                            )
                        )
                        want_pos += 1

        if not extracted:
            raise VideoPipelineError("Failed to materialize video frames")

        per_frame_toks, total_tok_target = compute_per_frame_token_budget(
            len(extracted), target_total_tokens=target_total_tokens
        )
        return ExtractedVideoPlan(
            duration_sec=actual_dur,
            source_fps=fps,
            total_candidates_scanned=len(cand_times),
            per_frame_max_tokens=per_frame_toks,
            target_total_tokens=total_tok_target,
            frames=extracted,
        )
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass
        bio.close()
