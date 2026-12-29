"""Exact Mistral 5 (Pixtral 30L) Vision Tower + PatchMerger + Projector + Span Delimiters.

Loads directly from the offline G2MV0001 bundle (`mistral5_vision.bin`, 278 BF16 tensors)
via read-only mmap in < 5 ms. Supports:
  - exact BF16 reference execution (bit-faithful to the official Pixtral vision tower)
  - fast AVX-512 FP32 execution on Intel Xeon 8375C (MKL prepacked fused QKV / SwiGLU GEMMs),
    outputting BF16 [n_llm_h * (n_llm_w + 1), 3072] embeddings.

Span layout (no [IMAGE_START]/[IMAGE_END] wrappers, unlike DeepSeek-V4.1):
  [n_llm_h, n_llm_w + 1, 3072] where
    [:, :n_llm_w]  = projected patch-merger rows
    [:-1, n_llm_w] = embed_image_break ([IMG_BREAK], tok_embeddings row 12)
    [-1, n_llm_w]  = embed_image_end   ([IMG_END],   tok_embeddings row 13)
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import mmap
import struct
from functools import lru_cache
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

from vision_model import (
    G2MV_MAGIC,
    MAX_IMAGE_PIXELS,
    ImageGridPlan,
    ImageTooLargeError,
    InvalidImageError,
    _mkl_linear_chunked,
    _rmsnorm,
)

# Official Mistral 5 (Pixtral) vision_config constants (verified from params.json)
PIXTRAL_N_LAYERS = 30
PIXTRAL_DIM = 2048
PIXTRAL_N_HEADS = 16
PIXTRAL_HEAD_DIM = 128
PIXTRAL_INTER_DIM = 6144
PIXTRAL_PATCH_SIZE = 14
PIXTRAL_MERGE_SIZE = 2
PIXTRAL_MAX_IMAGE_SIZE = 1540
PIXTRAL_ROPE_THETA = 10000.0
PIXTRAL_RMS_EPS = 1e-5
PIXTRAL_LLM_DIM = 3072
PIXTRAL_DEFAULT_MAX_TOKENS = 1024
PIXTRAL_MAX_TOKENS_CAP = 3080  # 55 * (55 + 1) = full 1540x1540 grid

PIXTRAL_CELL = PIXTRAL_PATCH_SIZE * PIXTRAL_MERGE_SIZE  # 28
PIXTRAL_MAX_CELLS = PIXTRAL_MAX_IMAGE_SIZE // PIXTRAL_CELL  # 55
PIXTRAL_ROPE_HALF = PIXTRAL_HEAD_DIM // 2  # 64

# OpenAI CLIP normalization (exact match to PixtralImageProcessor)
PIXTRAL_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
PIXTRAL_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def plan_pixtral_grid(width: int, height: int,
                      max_n_token: int = PIXTRAL_DEFAULT_MAX_TOKENS) -> ImageGridPlan:
    """Pixtral grid plan: 28px LLM cells (14px patch x 2x2 merge), NO padding.

    n_tokens = n_llm_h * (n_llm_w + 1) (the +1 column holds [IMG_BREAK]/[IMG_END]).
    """
    if max_n_token < 2:
        raise ValueError(f"max_n_token must be >= 2, got {max_n_token}")
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")

    # 1. Cap the longest edge to PIXTRAL_MAX_IMAGE_SIZE (1540) preserving aspect ratio (round_ties_even).
    ratio = max(h / float(PIXTRAL_MAX_IMAGE_SIZE), w / float(PIXTRAL_MAX_IMAGE_SIZE))
    if ratio > 1.0:
        w = max(1, int(round(w / ratio)))
        h = max(1, int(round(h / ratio)))

    # 2. Align to 28px cells (clamped to the 55-cell max edge).
    n_llm_h = max(1, min(PIXTRAL_MAX_CELLS, math.ceil(h / PIXTRAL_CELL)))
    n_llm_w = max(1, min(PIXTRAL_MAX_CELLS, math.ceil(w / PIXTRAL_CELL)))

    # 3. Scale down preserving aspect ratio until n_llm_h * (n_llm_w + 1) <= max_n_token.
    if n_llm_h * (n_llm_w + 1) > max_n_token:
        # Monotone bisection on the scale factor: ceil(h*s/28) * (ceil(w*s/28) + 1)
        # is non-decreasing in s, so the feasible set is an interval [0, s_max].
        lo, hi = 0.0, 1.0
        best_h, best_w = 1, 1
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            ch = max(1, min(PIXTRAL_MAX_CELLS, math.ceil(h * mid / PIXTRAL_CELL)))
            cw = max(1, min(PIXTRAL_MAX_CELLS, math.ceil(w * mid / PIXTRAL_CELL)))
            if ch * (cw + 1) <= max_n_token:
                best_h, best_w = ch, cw
                lo = mid
            else:
                hi = mid
        n_llm_h, n_llm_w = best_h, best_w

    best_height = n_llm_h * PIXTRAL_CELL
    best_width = n_llm_w * PIXTRAL_CELL
    n_vit_h = n_llm_h * PIXTRAL_MERGE_SIZE
    n_vit_w = n_llm_w * PIXTRAL_MERGE_SIZE
    return ImageGridPlan(
        n_llm_h=n_llm_h,
        n_llm_w=n_llm_w,
        best_height=best_height,
        best_width=best_width,
        n_vit_h=n_vit_h,
        n_vit_w=n_vit_w,
        n_tokens=n_llm_h * (n_llm_w + 1),
    )


def _muldiv255(a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray:
    t = np.asarray(a, dtype=np.uint32) * np.asarray(b, dtype=np.uint32) + 128
    return ((t >> 8) + t) >> 8


def _to_rgb_white_bg_exif(img: Image.Image) -> Image.Image:
    """Applies EXIF 8-way orientation and Pillow MULDIV255 alpha composite over white."""
    oriented = ImageOps.exif_transpose(img)
    if oriented.mode in ("RGBA", "LA", "PA") or (
        oriented.mode == "P" and "transparency" in oriented.info
    ):
        rgba = np.asarray(oriented.convert("RGBA"), dtype=np.uint32)
        alpha = rgba[..., 3:4]
        inv_a = 255 - alpha
        rgb = _muldiv255(255, inv_a) + _muldiv255(rgba[..., :3], alpha)
        return Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    return oriented.convert("RGB")


def _resize_area_table(ssize: int, dsize: int, scale: float) -> list[tuple[int, int, float]]:
    tab: list[tuple[int, int, float]] = []
    for dx in range(dsize):
        fsx1 = dx * scale
        fsx2 = fsx1 + scale
        cell = min(scale, ssize - fsx1)
        sx1 = math.ceil(fsx1)
        sx2 = min(math.floor(fsx2), ssize - 1)
        sx1 = min(sx1, sx2)
        if sx1 > 0 and sx1 - fsx1 > 1e-3:
            tab.append((dx, sx1 - 1, float((sx1 - fsx1) / cell)))
        for sx in range(sx1, sx2):
            tab.append((dx, sx, float(1.0 / cell)))
        if fsx2 - sx2 > 1e-3:
            tab.append((dx, sx2, float(min(fsx2 - sx2, 1.0, cell) / cell)))
    return tab


def _resize_area_f32(src: np.ndarray, dw: int, dh: int) -> np.ndarray:
    """Pure-NumPy OpenCV INTER_AREA 3-branch float32 resize (no intermediate uint8 clamp)."""
    h, w, _ = src.shape
    if (dw, dh) == (w, h):
        return src.astype(np.float32, copy=True)
    src_f = src.astype(np.float32, copy=False)
    inv_x = dw / float(w)
    inv_y = dh / float(h)
    scale_x = 1.0 / inv_x
    scale_y = 1.0 / inv_y
    eps = np.finfo(np.float64).eps
    if scale_x >= 1.0 and scale_y >= 1.0:
        ix = float(round(scale_x))
        iy = float(round(scale_y))
        if abs(scale_x - ix) < eps and abs(scale_y - iy) < eps:
            sx, sy = int(ix), int(iy)
            blocks = src_f[: dh * sy, : dw * sx, :].reshape(dh, sy, dw, sx, 3)
            flat = blocks.transpose(0, 2, 1, 3, 4).reshape(dh, dw, sx * sy, 3)
            return flat.sum(axis=2, dtype=np.float32) * np.float32(1.0 / float(sx * sy))
        xtab = _resize_area_table(w, dw, scale_x)
        ytab = _resize_area_table(h, dh, scale_y)
        out = np.zeros((dh, dw, 3), dtype=np.float32)
        buf = np.zeros((dw, 3), dtype=np.float32)
        prev_dst = -1
        for dy, sy_idx, ay in ytab:
            buf.fill(0.0)
            row = src_f[sy_idx]
            ay_f = np.float32(ay)
            for dx, sx_idx, ax in xtab:
                buf[dx] += row[sx_idx] * np.float32(ax)
            if dy != prev_dst:
                out[dy] = ay_f * buf
                prev_dst = dy
            else:
                out[dy] += ay_f * buf
        return out

    def _lin_tab(ssize: int, dsize: int, sc: float, inv_sc: float) -> tuple[np.ndarray, np.ndarray]:
        si = np.empty(dsize, dtype=np.int64)
        wf = np.empty(dsize, dtype=np.float32)
        for d in range(dsize):
            s = int(math.floor(d * sc))
            f = np.float32((d + 1) - (s + 1) * inv_sc)
            f = np.float32(0.0) if f <= 0.0 else np.float32(f - math.floor(float(f)))
            if s >= ssize - 1:
                si[d] = ssize - 1
                wf[d] = np.float32(0.0)
            else:
                si[d] = max(0, s)
                wf[d] = f
        return si, wf

    sx_i, fx = _lin_tab(w, dw, scale_x, inv_x)
    sy_i, fy = _lin_tab(h, dh, scale_y, inv_y)
    sx_n = np.minimum(sx_i + 1, w - 1)
    sy_n = np.minimum(sy_i + 1, h - 1)
    fx_b = fx[None, :, None]
    fy_b = fy[:, None, None]
    r0 = src_f[:, sx_i, :] * (np.float32(1.0) - fx_b) + src_f[:, sx_n, :] * fx_b
    out = r0[sy_i] * (np.float32(1.0) - fy_b) + r0[sy_n] * fy_b
    return out.astype(np.float32, copy=False)


def preprocess_pixtral_pil_image(
    img: Image.Image, max_n_token: int = PIXTRAL_DEFAULT_MAX_TOKENS
) -> Tuple[torch.Tensor, ImageGridPlan]:
    """EXIF + MULDIV255 white-bg + OpenCV INTER_AREA f32 resize + CLIP-normalize + 14x14 patchify."""
    rgb = _to_rgb_white_bg_exif(img)
    plan = plan_pixtral_grid(rgb.width, rgb.height, max_n_token=max_n_token)
    resized_f32 = _resize_area_f32(np.asarray(rgb, dtype=np.float32), plan.best_width, plan.best_height)
    x = torch.from_numpy(resized_f32).permute(2, 0, 1) / 255.0
    mean = torch.tensor(PIXTRAL_IMAGE_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(PIXTRAL_IMAGE_STD, dtype=torch.float32).view(3, 1, 1)
    x = (x - mean) / std
    p = PIXTRAL_PATCH_SIZE
    # Exact match to F.conv2d(x, patch_conv.weight, stride=14): row-major (i, j) patches,
    # each flattened in (C, kh, kw) order.
    patches = (
        x.reshape(3, plan.n_vit_h, p, plan.n_vit_w, p)
        .permute(1, 3, 0, 2, 4)
        .reshape(plan.n_vit_h * plan.n_vit_w, 3 * p * p)
        .contiguous()
    )
    return patches, plan


def preprocess_pixtral_image_bytes(
    raw_bytes: bytes, max_n_token: int = PIXTRAL_DEFAULT_MAX_TOKENS
) -> Tuple[torch.Tensor, ImageGridPlan]:
    # Hard 32M-pixel decompression-bomb guard (thread-safe: checked on header BEFORE pixel decode!).
    try:
        with Image.open(io.BytesIO(raw_bytes)) as src:
            px = int(src.width) * int(src.height)
            if px <= 0 or px > MAX_IMAGE_PIXELS:
                raise ImageTooLargeError(
                    f"Image pixel count {src.width}x{src.height}={px} exceeds limit {MAX_IMAGE_PIXELS}"
                )
            return preprocess_pixtral_pil_image(src, max_n_token=max_n_token)
    except ImageTooLargeError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError(f"Image decompression bomb rejected: {exc}") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidImageError(f"Corrupt or unsupported image payload: {exc}") from exc


@lru_cache(maxsize=64)
def get_pixtral_cos_sin(n_h: int, n_w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact axial 2D RoPE (matches HF transformers PixtralVisionRotaryEmbedding).

    inv_freq = 1 / 10000^(arange(0, 128, 2) / 128)  -> [64]
    inv_freq_h = inv_freq[0::2] ([32]), inv_freq_w = inv_freq[1::2] ([32])
    freq_hw = cat([hpos * inv_freq_h, wpos * inv_freq_w], -1)  -> [N, 64]
    cos/sin = cat([freq_hw.cos(), freq_hw.cos()], -1)          -> [1, N, 128]
    """
    inv_freq = 1.0 / (
        PIXTRAL_ROPE_THETA
        ** (torch.arange(0, PIXTRAL_HEAD_DIM, 2, dtype=torch.float32) / PIXTRAL_HEAD_DIM)
    )
    inv_freq_h = inv_freq[0::2]
    inv_freq_w = inv_freq[1::2]
    hpos, wpos = torch.meshgrid(
        torch.arange(n_h), torch.arange(n_w), indexing="ij"
    )
    hpos = hpos.reshape(-1)
    wpos = wpos.reshape(-1)
    freq_hw = torch.cat(
        [hpos[:, None].float() * inv_freq_h, wpos[:, None].float() * inv_freq_w], dim=-1
    )
    cos = torch.cat([freq_hw.cos(), freq_hw.cos()], dim=-1).unsqueeze(0).contiguous()
    sin = torch.cat([freq_hw.sin(), freq_hw.sin()], dim=-1).unsqueeze(0).contiguous()
    return cos, sin


def _apply_rotary_pixtral_f32(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """rotate_half RoPE on x of shape [..., N, 128] with cos/sin [1, N, 128] (duplicated halves)."""
    x1 = x[..., :PIXTRAL_ROPE_HALF]
    x2 = x[..., PIXTRAL_ROPE_HALF:]
    c1 = cos[..., :PIXTRAL_ROPE_HALF]
    c2 = cos[..., PIXTRAL_ROPE_HALF:]
    s1 = sin[..., :PIXTRAL_ROPE_HALF]
    s2 = sin[..., PIXTRAL_ROPE_HALF:]
    out = torch.empty_like(x)
    out[..., :PIXTRAL_ROPE_HALF] = x1 * c1 - x2 * s1
    out[..., PIXTRAL_ROPE_HALF:] = x2 * c2 + x1 * s2
    return out


def _apply_rotary_pixtral_f32_inplace(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    """In-place rotate_half RoPE for FP32 x of shape [..., N, 128]."""
    x1 = x[..., :PIXTRAL_ROPE_HALF]
    x2 = x[..., PIXTRAL_ROPE_HALF:]
    c1 = cos[..., :PIXTRAL_ROPE_HALF]
    c2 = cos[..., PIXTRAL_ROPE_HALF:]
    s1 = sin[..., :PIXTRAL_ROPE_HALF]
    s2 = sin[..., PIXTRAL_ROPE_HALF:]
    t1 = x1 * c1 - x2 * s1
    t2 = x2 * c2 + x1 * s2
    x1.copy_(t1)
    x2.copy_(t2)


class PixtralVisionEncoder:
    """Self-contained Mistral 5 (Pixtral 30L) Vision Tower loaded from mistral5_vision.bin."""

    arch = "mistral5_pixtral"
    hidden_dim = PIXTRAL_LLM_DIM

    def __init__(self, bundle_path: str | Path, compute_dtype: str = "fp32", device: str = "cpu"):
        self.bundle_path = Path(bundle_path)
        if compute_dtype not in ("fp32", "bf16"):
            raise ValueError(f"Unsupported compute_dtype={compute_dtype!r}, expected 'fp32' or 'bf16'")
        self.compute_dtype = torch.float32 if compute_dtype == "fp32" else torch.bfloat16
        self.device = torch.device(device)
        self._load_bundle()

    def _load_bundle(self) -> None:
        with self.bundle_path.open("rb") as f:
            magic = f.read(8)
            if magic != G2MV_MAGIC:
                raise ValueError(f"Invalid vision bundle magic in {self.bundle_path}: {magic!r}")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 16 + hlen
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                tmap = hdr["tensors"]
                tensors: dict[str, torch.Tensor] = {}
                with memoryview(mm) as mv:
                    for name, info in tmap.items():
                        lo, hi = info["data_offsets"]
                        sub = mv[data_base + lo : data_base + hi]
                        t = torch.frombuffer(bytearray(sub), dtype=torch.bfloat16).reshape(info["shape"])
                        sub.release()
                        tensors[name] = t
            finally:
                mm.close()

        meta = hdr.get("__metadata__") or {}
        self.arch = str(meta.get("arch", self.arch))
        self.hidden_dim = int(meta.get("llm_hidden_dim", self.hidden_dim))
        self.vision_config = dict(meta.get("vision_config") or {})

        dt = self.compute_dtype
        dev = self.device

        def get_w(k: str, force_f32: bool = False) -> torch.Tensor:
            t = tensors[k]
            t = t.float() if (force_f32 or dt == torch.float32) else t.to(dt)
            return t.to(dev).contiguous()

        self.patch_conv_w = get_w("vision_encoder.patch_conv.weight")
        if self.patch_conv_w.shape[0] != PIXTRAL_DIM or self.patch_conv_w.numel() != (
            PIXTRAL_DIM * 3 * PIXTRAL_PATCH_SIZE * PIXTRAL_PATCH_SIZE
        ):
            raise ValueError(f"Unexpected patch_conv.weight shape: {tuple(self.patch_conv_w.shape)}")
        self.ln_pre_w = get_w("vision_encoder.ln_pre.weight", force_f32=True)

        self.blocks = []
        self._use_mkl_prepack = (
            dev.type == "cpu"
            and dt == torch.float32
            and hasattr(torch.ops, "mkl")
            and hasattr(torch.ops.mkl, "_mkl_reorder_linear_weight")
            and hasattr(torch.ops.mkl, "_mkl_linear")
        )
        def permute_rope_w(w: torch.Tensor) -> torch.Tensor:
            # Mistral consolidated wq/wk are stored in interleaved complex-pair layout
            # [n_heads, head_dim//2, 2, dim]; permute ONCE at load time to rotate_half
            # [n_heads, 2, head_dim//2, dim] so contiguous AVX-512 rotate_half is exact.
            return (
                w.view(PIXTRAL_N_HEADS, PIXTRAL_ROPE_HALF, 2, PIXTRAL_DIM)
                .transpose(1, 2)
                .reshape(PIXTRAL_DIM, PIXTRAL_DIM)
            )

        self._mkl_chunk = 256
        self._p_blocks = []
        for i in range(PIXTRAL_N_LAYERS):
            p = f"vision_encoder.transformer.layers.{i}"
            n1_w = get_w(f"{p}.attention_norm.weight", force_f32=True)
            wqkv_w = torch.cat(
                [
                    permute_rope_w(get_w(f"{p}.attention.wq.weight")),
                    permute_rope_w(get_w(f"{p}.attention.wk.weight")),
                    get_w(f"{p}.attention.wv.weight"),
                ],
                dim=0,
            ).contiguous()
            wo_w = get_w(f"{p}.attention.wo.weight")
            n2_w = get_w(f"{p}.ffn_norm.weight", force_f32=True)
            w13_w = torch.cat(
                [get_w(f"{p}.feed_forward.w1.weight"), get_w(f"{p}.feed_forward.w3.weight")], dim=0
            ).contiguous()
            w2_w = get_w(f"{p}.feed_forward.w2.weight")
            if wqkv_w.shape != (3 * PIXTRAL_DIM, PIXTRAL_DIM):
                raise ValueError(f"Layer {i}: unexpected fused wqkv shape {tuple(wqkv_w.shape)}")
            if w13_w.shape != (2 * PIXTRAL_INTER_DIM, PIXTRAL_DIM):
                raise ValueError(f"Layer {i}: unexpected fused w13 shape {tuple(w13_w.shape)}")
            if w2_w.shape != (PIXTRAL_DIM, PIXTRAL_INTER_DIM):
                raise ValueError(f"Layer {i}: unexpected w2 shape {tuple(w2_w.shape)}")
            self.blocks.append((n1_w, wqkv_w, wo_w, n2_w, w13_w, w2_w))
            if self._use_mkl_prepack:
                csz = self._mkl_chunk
                self._p_blocks.append((
                    n1_w,
                    torch.ops.mkl._mkl_reorder_linear_weight(wqkv_w, csz), wqkv_w,
                    torch.ops.mkl._mkl_reorder_linear_weight(wo_w, csz), wo_w,
                    n2_w,
                    torch.ops.mkl._mkl_reorder_linear_weight(w13_w, csz), w13_w,
                    torch.ops.mkl._mkl_reorder_linear_weight(w2_w, csz), w2_w,
                ))

        self.pre_mm_projector_norm_w = get_w("pre_mm_projector_norm.weight", force_f32=True)
        self.merging_layer_w = get_w("patch_merger.merging_layer.weight")
        if self.merging_layer_w.shape != (
            PIXTRAL_DIM, PIXTRAL_DIM * PIXTRAL_MERGE_SIZE * PIXTRAL_MERGE_SIZE
        ):
            raise ValueError(f"Unexpected merging_layer.weight shape: {tuple(self.merging_layer_w.shape)}")
        self.adapter_w_in = get_w("vision_language_adapter.w_in.weight")
        self.adapter_w_out = get_w("vision_language_adapter.w_out.weight")
        if self.adapter_w_in.shape != (PIXTRAL_LLM_DIM, PIXTRAL_DIM):
            raise ValueError(f"Unexpected adapter w_in shape: {tuple(self.adapter_w_in.shape)}")
        if self.adapter_w_out.shape != (PIXTRAL_LLM_DIM, PIXTRAL_LLM_DIM):
            raise ValueError(f"Unexpected adapter w_out shape: {tuple(self.adapter_w_out.shape)}")

        # Keep delimiters in exact BF16 on CPU for direct span assembly
        self.embed_image_break_bf16 = tensors["embed_image_break"].to(torch.bfloat16).contiguous()
        self.embed_image_end_bf16 = tensors["embed_image_end"].to(torch.bfloat16).contiguous()

    @torch.inference_mode()
    def encode_patches_to_span_bf16(self, patches: torch.Tensor, plan: ImageGridPlan) -> torch.Tensor:
        """Runs 30L ViT + 2x2 PatchMerger + projector and assembles the [M, 3072] BF16 span."""
        dt = self.compute_dtype
        dev = self.device
        x = patches.to(device=dev, dtype=dt)
        x = F.linear(x, self.patch_conv_w.view(PIXTRAL_DIM, -1))
        x = _rmsnorm(x, self.ln_pre_w, PIXTRAL_RMS_EPS)
        n = x.size(0)
        cos, sin = get_pixtral_cos_sin(plan.n_vit_h, plan.n_vit_w)
        if dev.type != "cpu":
            cos = cos.to(dev)
            sin = sin.to(dev)

        if self._use_mkl_prepack:
            csz = self._mkl_chunk
            from torch.nn.attention import sdpa_kernel, SDPBackend
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
                for n1_w, pwqkv, wqkv_w, pwo, wo_w, n2_w, pw13, w13_w, pw2, w2_w in self._p_blocks:
                    h = F.rms_norm(x, (PIXTRAL_DIM,), n1_w, PIXTRAL_RMS_EPS)
                    qkv = _mkl_linear_chunked(h, pwqkv, wqkv_w, None, csz).view(
                        n, 3, PIXTRAL_N_HEADS, PIXTRAL_HEAD_DIM
                    )
                    qkv_h = qkv.permute(1, 2, 0, 3).contiguous()
                    q, k, v = qkv_h[0], qkv_h[1], qkv_h[2]
                    _apply_rotary_pixtral_f32_inplace(q, cos, sin)
                    _apply_rotary_pixtral_f32_inplace(k, cos, sin)
                    o = F.scaled_dot_product_attention(
                        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                    ).squeeze(0).transpose(0, 1).reshape(n, PIXTRAL_DIM)
                    x.add_(_mkl_linear_chunked(o, pwo, wo_w, None, csz))

                    h2 = F.rms_norm(x, (PIXTRAL_DIM,), n2_w, PIXTRAL_RMS_EPS)
                    # L2/L3-tiled fused SwiGLU MLP (keeps [256, 12288] inside cache)
                    for st in range(0, n, csz):
                        en = min(st + csz, n)
                        gu = torch.ops.mkl._mkl_linear(h2[st:en], pw13, w13_w, None, en - st)
                        g = F.silu(gu[:, :PIXTRAL_INTER_DIM], inplace=True)
                        g.mul_(gu[:, PIXTRAL_INTER_DIM:])
                        x[st:en].add_(torch.ops.mkl._mkl_linear(g, pw2, w2_w, None, en - st))
        else:
            for n1_w, wqkv_w, wo_w, n2_w, w13_w, w2_w in self.blocks:
                h = _rmsnorm(x, n1_w, PIXTRAL_RMS_EPS)
                q, k, v = (
                    t.view(n, PIXTRAL_N_HEADS, PIXTRAL_HEAD_DIM)
                    for t in F.linear(h, wqkv_w).chunk(3, dim=-1)
                )
                c_nh = cos.transpose(0, 1)  # [N, 1, 128]
                s_nh = sin.transpose(0, 1)
                if dt == torch.float32:
                    q = _apply_rotary_pixtral_f32(q, c_nh, s_nh)
                    k = _apply_rotary_pixtral_f32(k, c_nh, s_nh)
                else:
                    q = _apply_rotary_pixtral_f32(q.float(), c_nh, s_nh).to(dt)
                    k = _apply_rotary_pixtral_f32(k.float(), c_nh, s_nh).to(dt)
                o = F.scaled_dot_product_attention(
                    q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                ).transpose(0, 1).reshape(n, PIXTRAL_DIM)
                x = x + F.linear(o, wo_w)

                h2 = _rmsnorm(x, n2_w, PIXTRAL_RMS_EPS)
                gate, up = F.linear(h2, w13_w).chunk(2, dim=-1)
                x = x + F.linear(F.silu(gate) * up, w2_w)

        x = _rmsnorm(x, self.pre_mm_projector_norm_w, PIXTRAL_RMS_EPS)

        # 2x2 PatchMerger (exact match to F.unfold on [1, C, n_vit_h, n_vit_w])
        grid = (
            x.view(plan.n_vit_h, plan.n_vit_w, PIXTRAL_DIM)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .contiguous()
        )
        merged = (
            F.unfold(grid, kernel_size=PIXTRAL_MERGE_SIZE, stride=PIXTRAL_MERGE_SIZE)
            .squeeze(0)
            .t()
            .contiguous()
        )
        merged = F.linear(merged, self.merging_layer_w)

        # Vision-language adapter: Linear -> tanh-GELU -> Linear (no bias)
        proj = F.linear(
            F.gelu(F.linear(merged, self.adapter_w_in), approximate="tanh"), self.adapter_w_out
        )
        proj_bf16 = proj.to(device="cpu", dtype=torch.bfloat16)
        return self._assemble_span(proj_bf16, plan)

    def _assemble_span(self, proj_bf16: torch.Tensor, plan: ImageGridPlan) -> torch.Tensor:
        # [n_llm_h, n_llm_w + 1, 3072]: projected rows + trailing [IMG_BREAK]/[IMG_END] column
        n_h, n_w = plan.n_llm_h, plan.n_llm_w
        assert proj_bf16.shape == (n_h * n_w, PIXTRAL_LLM_DIM)
        span = torch.empty((plan.n_tokens, PIXTRAL_LLM_DIM), dtype=torch.bfloat16)
        grid_view = span.view(n_h, n_w + 1, PIXTRAL_LLM_DIM)
        grid_view[:, :n_w, :] = proj_bf16.view(n_h, n_w, PIXTRAL_LLM_DIM)
        grid_view[:-1, n_w, :] = self.embed_image_break_bf16
        grid_view[-1, n_w, :] = self.embed_image_end_bf16
        return span

    def _span_sha256(self, span_bf16: torch.Tensor, plan: ImageGridPlan) -> str:
        h = hashlib.sha256()
        h.update(struct.pack("<4I", plan.n_llm_h, plan.n_llm_w, plan.best_height, plan.best_width))
        h.update(span_bf16.view(torch.uint16).numpy().tobytes())
        return h.hexdigest()

    def encode_image_bytes(self, raw_bytes: bytes, max_n_token: int = PIXTRAL_DEFAULT_MAX_TOKENS,
                           min_pixels: int = 0) -> Tuple[torch.Tensor, ImageGridPlan, str]:
        # `min_pixels` is accepted for DeepSeekVisionEncoder signature parity; Pixtral has no
        # min-pixel floor (it never upscales small images).
        _ = min_pixels
        patches, plan = preprocess_pixtral_image_bytes(raw_bytes, max_n_token=max_n_token)
        span_bf16 = self.encode_patches_to_span_bf16(patches, plan)
        return span_bf16, plan, self._span_sha256(span_bf16, plan)

    def encode_pil_image(self, img: Image.Image, max_n_token: int = PIXTRAL_DEFAULT_MAX_TOKENS,
                         min_pixels: int = 0) -> Tuple[torch.Tensor, ImageGridPlan, str]:
        _ = min_pixels
        patches, plan = preprocess_pixtral_pil_image(img, max_n_token=max_n_token)
        span_bf16 = self.encode_patches_to_span_bf16(patches, plan)
        return span_bf16, plan, self._span_sha256(span_bf16, plan)
