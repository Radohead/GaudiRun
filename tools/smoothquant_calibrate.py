#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline SmoothQuant Static-Fold Calibrator & Gaudi2 FP8_143 Simulator (Probe B Phase 1).

Computes per-channel SmoothQuant smoothing vectors:
    s_j = clamp(max(|X_j|)^alpha / max(|W_j|)^(1 - alpha), min_scale, max_scale)
so that:
    Y = X @ W^T == (X / s) @ (W * s)^T = X_fold @ W_fold^T

Target hardware: Intel Gaudi2 IEEE FP8_143 (bias-7, max finite = 240.0 / 0x77;
entire E=15 range 0x78..0x7F and 0xF8..0xFF is Inf/NaN poison and strictly forbidden).

Features:
  - Pure Python stdlib core (zero mandatory third-party deps; optional NumPy path for large .npz/.g2w).
  - Read-only G2MW0001 (.g2w) header compatibility inspector (--inspect-g2w).
  - Full alpha sweep (default 0.3..0.7) comparing FP32 ref vs naive 1-pass static FP8_143
    vs SmoothQuant 1-pass static FP8_143 vs 2-row Hi+Lo dynamic FP8_143.
  - Non-canceling Rule 18 metrics: rel_l2, row_max_rel_l2, max_abs_err, p99_abs_err,
    cosine, static_clip_rate, top1_flip_rate, e15_poison_count, algebraic identity error.
  - Built-in --self-test with 6 prove-RED fault injections.

Zero hardcoded host paths or private IPs.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import struct
import sys
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

FP8_143_MAX = 240.0
FP8_143_EXP15_MASK = 0x78


@dataclass(frozen=True)
class DenseLayerSpec:
    name: str
    out_dim: int
    in_dim: int
    predecessor: str
    shared_consumers: Tuple[str, ...]
    fold_mode: str  # static_norm_fold | static_linear_fold | static_quant_only | blocked_w2
    notes: str


# DSV4.1 Dense linear projections (verified against pack_dsv41_g2w.py & dsv41_engine.cpp).
DSV41_DENSE_SPECS: Tuple[DenseLayerSpec, ...] = (
    DenseLayerSpec(
        "attn.wq_a", 1280, 5120, "attn_norm", ("attn.wkv", "comp.wkv", "comp.wgate"),
        "static_norm_fold",
        "Joint s_qkv[5120] across wq_a+wkv (and fold s into BF16 comp.* on L2/8/14/20, or static-quant inside final_norm_f8).",
    ),
    DenseLayerSpec(
        "attn.wkv", 512, 5120, "attn_norm", ("attn.wq_a", "comp.wkv", "comp.wgate"),
        "static_norm_fold",
        "Shares x_norm with attn.wq_a; uses same joint s_qkv[5120] (exact in merged wqkv [1792, 5120]).",
    ),
    DenseLayerSpec(
        "attn.wq_b", 32768, 1280, "attn.q_norm", ("idx.wq_b",),
        "static_norm_fold",
        "Cleanest high-ROI fold: sc_.qr only feeds wq_b and idx.wq_b (joint s_qr[1280], zero nonlinear consumer).",
    ),
    DenseLayerSpec(
        "idx.wq_b", 4096, 1280, "attn.q_norm", ("attn.wq_b",),
        "static_norm_fold",
        "Shares sc_.qr with attn.wq_b on L2/8/14/20/24/28/32/36; folds identically into joint s_qr[1280].",
    ),
    DenseLayerSpec(
        "attn.wo_a", 1024, 4096, "o_invrope", (),
        "static_quant_only",
        "No preceding RMSNorm (8 independent groups of 4096). Phase 2 Step 2: per-channel 1/s inside o_invrope_f8_sq_1pass.",
    ),
    DenseLayerSpec(
        "attn.wo_b", 5120, 8192, "attn.wo_a", (),
        "static_linear_fold",
        "Pure linear chain wo_b @ wo_a: exact offline fold wo_a_fold = diag(1/s) @ wo_a, wo_b_fold = wo_b @ diag(s).",
    ),
    DenseLayerSpec(
        "shared.w13", 4608, 5120, "ffn_norm", ("gate.w", "moe.w13"),
        "static_quant_only",
        "ffn_norm feeds precision-sensitive FP32 router gate.w and MXFP4 moe.w13; keep ffn_norm unscaled and fold 1/s inside shared quant.",
    ),
    DenseLayerSpec(
        "shared.w2", 5120, 2304, "sh_swiglu", (),
        "blocked_w2",
        "Post-SwiGLU activation (no RMSNorm); use_fp8_sh2_=false in baseline. Plain 1-pass FP8 on w2 risks ~25x rel_l2 regression.",
    ),
)


# ---------------------------------------------------------------------------
# Exact Gaudi2 IEEE FP8_143 (bias-7, max=240.0, E=15 poison forbidden) codec
# ---------------------------------------------------------------------------

def _build_fp8_143_decode_lut() -> List[float]:
    lut = [0.0] * 256
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        man = code & 0x07
        if exp == 15:
            lut[code] = float("nan")
        elif exp == 0:
            lut[code] = sign * (man / 8.0) * (2.0 ** -6)
        else:
            lut[code] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_143_LUT: Tuple[float, ...] = tuple(_build_fp8_143_decode_lut())
_POS_FP8_VALS: Tuple[Tuple[float, int], ...] = tuple(
    (FP8_143_LUT[c], c) for c in range(0x78)
)


def float_to_fp8_143_byte(x: float) -> int:
    """Round-to-nearest-even encode to Gaudi2 IEEE FP8_143 clamped to [-240.0, 240.0] (never E=15)."""
    if math.isnan(x):
        return 0x00
    sgn = 0x80 if math.copysign(1.0, x) < 0.0 else 0x00
    ax = abs(x)
    if math.isinf(ax) or ax >= FP8_143_MAX:
        return sgn | 0x77
    if ax == 0.0:
        return 0x00
    best_code = 0
    best_err = ax
    # Small 120-entry monotonic table: fast enough for pure-stdlib calibration & exact RNE ties-to-even.
    lo, hi = 0, len(_POS_FP8_VALS) - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if _POS_FP8_VALS[mid][0] < ax:
            lo = mid + 1
        else:
            hi = mid
    for cand_idx in (lo - 1, lo):
        if 0 <= cand_idx < len(_POS_FP8_VALS):
            v, c = _POS_FP8_VALS[cand_idx]
            err = abs(ax - v)
            if err < best_err - 1e-30:
                best_err = err
                best_code = c
            elif abs(err - best_err) <= 1e-30:
                # Ties to even LSB
                if (c & 1) == 0:
                    best_code = c
    if best_code == 0:
        return 0x00
    return sgn | best_code


def fp8_143_byte_to_float(code: int) -> float:
    return FP8_143_LUT[code & 0xFF]


def assert_no_e15_poison(codes: Sequence[int], label: str = "fp8") -> None:
    """Fail-closed check: entire E=15 range (0x78..0x7F, 0xF8..0xFF) is NaN/Inf on Gaudi2."""
    for idx, c in enumerate(codes):
        b = int(c) & 0xFF
        if (b & FP8_143_EXP15_MASK) == FP8_143_EXP15_MASK:
            raise ValueError(f"{label}: E=15 poison byte 0x{b:02X} detected at index {idx}")


def g2m_pot_exp_240(peak: float) -> int:
    """Exact Python mirror of dsv41_mxfp8_deq_f8_pc_gaudi2.c:g2m_pot_exp_240."""
    if not math.isfinite(peak) or peak <= 1e-30:
        return 0
    bits = struct.unpack("<I", struct.pack("<f", float(peak)))[0]
    exp = (bits >> 23) & 0xFF
    man = bits & 0x7FFFFF
    power = exp - 134 + (1 if man > 0x700000 else 0)
    return max(-64, min(64, power))


# ---------------------------------------------------------------------------
# SmoothQuant pure-core validation, folding, and error evaluation
# ---------------------------------------------------------------------------

def validate_scales(
    scales: Sequence[float],
    expected_dim: int,
    min_scale: float = 1e-4,
    max_scale: float = 1e4,
    label: str = "smoothquant_scales",
) -> None:
    if len(scales) != expected_dim or expected_dim <= 0:
        raise ValueError(f"{label}: length mismatch got {len(scales)}, expected {expected_dim}")
    for j, s in enumerate(scales):
        if not math.isfinite(s):
            raise ValueError(f"{label}[{j}]: non-finite scale {s!r}")
        if s <= 0.0:
            raise ValueError(f"{label}[{j}]: non-positive scale {s!r}")
        if s < min_scale or s > max_scale:
            raise ValueError(
                f"{label}[{j}]: scale {s!r} outside safe bounds [{min_scale}, {max_scale}]"
            )


def compute_smoothquant_scales(
    act_abs_max: Sequence[float],
    w_abs_max: Sequence[float],
    alpha: float = 0.5,
    eps: float = 1e-5,
    min_scale: float = 1e-4,
    max_scale: float = 1e4,
) -> List[float]:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if len(act_abs_max) != len(w_abs_max) or not act_abs_max:
        raise ValueError(
            f"dimension mismatch: len(act_abs_max)={len(act_abs_max)} vs len(w_abs_max)={len(w_abs_max)}"
        )
    out: List[float] = []
    for j, (xa, wa) in enumerate(zip(act_abs_max, w_abs_max)):
        if not (math.isfinite(xa) and math.isfinite(wa)):
            raise ValueError(f"non-finite abs_max at channel {j}: x={xa!r}, w={wa!r}")
        if xa < 0.0 or wa < 0.0:
            raise ValueError(f"negative abs_max at channel {j}: x={xa!r}, w={wa!r}")
        if xa <= eps or wa <= eps:
            # Dead/near-zero channel: neutral scale 1.0 avoids exploding folds
            out.append(1.0)
            continue
        raw = (xa ** alpha) / (wa ** (1.0 - alpha))
        clamped = max(min_scale, min(max_scale, raw))
        out.append(clamped)
    validate_scales(out, len(act_abs_max), min_scale=min_scale, max_scale=max_scale)
    return out


def _col_abs_max(mat: Sequence[Sequence[float]]) -> List[float]:
    if not mat or not mat[0]:
        raise ValueError("empty matrix")
    k = len(mat[0])
    mx = [0.0] * k
    for r, row in enumerate(mat):
        if len(row) != k:
            raise ValueError(f"ragged matrix row {r}: {len(row)} != {k}")
        for j, v in enumerate(row):
            av = abs(v)
            if av > mx[j]:
                mx[j] = av
    return mx


def _matmul_xwt(x: Sequence[Sequence[float]], w: Sequence[Sequence[float]]) -> List[List[float]]:
    """Compute Y = X @ W^T where X is [M, K] and W is [N, K]."""
    m = len(x)
    k = len(x[0])
    n = len(w)
    if len(w[0]) != k:
        raise ValueError(f"shape mismatch: X K={k} vs W K={len(w[0])}")
    y: List[List[float]] = []
    for i in range(m):
        xi = x[i]
        row = []
        for o in range(n):
            wo = w[o]
            acc = 0.0
            for j in range(k):
                acc += xi[j] * wo[j]
            row.append(acc)
        y.append(row)
    return y


def quant_weight_pc_pot(w: Sequence[Sequence[float]]) -> Tuple[List[List[float]], List[float], int]:
    """Quantize W [N, K] per output row with Gaudi2 tight PoT FP8_143 (mirrors mxfp8_deq_f8_pc)."""
    n = len(w)
    k = len(w[0])
    w_q: List[List[float]] = []
    c_scales: List[float] = []
    all_codes: List[int] = []
    for o in range(n):
        row = w[o]
        peak = max(abs(v) for v in row)
        p = g2m_pot_exp_240(peak)
        sc = 2.0 ** p if peak > 1e-30 else 1.0
        inv = (2.0 ** (-p)) if peak > 1e-30 else 0.0
        qrow = []
        for v in row:
            code = float_to_fp8_143_byte(v * inv)
            all_codes.append(code)
            qrow.append(fp8_143_byte_to_float(code) * sc)
        w_q.append(qrow)
        c_scales.append(sc)
    assert_no_e15_poison(all_codes, "weight_pc_fp8_143")
    return w_q, c_scales, 0


def quant_act_static_1pass(
    x: Sequence[Sequence[float]],
    x_scale: float,
) -> Tuple[List[List[float]], float, float, float, int]:
    """1-pass static-scale FP8_143 activation quantization.

    Returns (x_q, clip_rate, subnorm_rate, underflow_rate, poison_cnt).
    """
    if not math.isfinite(x_scale) or x_scale <= 0.0:
        raise ValueError(f"invalid static x_scale={x_scale!r}")
    inv = 1.0 / x_scale
    x_q: List[List[float]] = []
    clipped = 0
    subnorm = 0
    underflow = 0
    total = 0
    codes: List[int] = []
    for row in x:
        qr = []
        for v in row:
            total += 1
            scaled = v * inv
            asc = abs(scaled)
            if asc > FP8_143_MAX:
                clipped += 1
            if asc < (2.0 ** -6):
                subnorm += 1
            if asc < (2.0 ** -9):
                underflow += 1
            c = float_to_fp8_143_byte(scaled)
            codes.append(c)
            qr.append(fp8_143_byte_to_float(c) * x_scale)
        x_q.append(qr)
    assert_no_e15_poison(codes, "act_static_fp8_143")
    denom = float(total) if total else 1.0
    return x_q, clipped / denom, subnorm / denom, underflow / denom, 0


def quant_int8_symmetric_ref(
    x: Sequence[Sequence[float]],
    w: Sequence[Sequence[float]],
    x_scale: float,
) -> List[List[float]]:
    """Reference symmetric INT8 matmul (for apples-to-apples SmoothQuant INT8 vs FP8_143 proof)."""
    inv_x = 1.0 / max(x_scale, 1e-30)
    xq = [[max(-127, min(127, round(v * inv_x))) * x_scale for v in row] for row in x]
    wq: List[List[float]] = []
    for row in w:
        pk = max(abs(v) for v in row)
        sc = (pk / 127.0) if pk > 1e-30 else 1.0
        wq.append([max(-127, min(127, round(v / sc))) * sc for v in row])
    return _matmul_xwt(xq, wq)


def quant_act_hilo_dyn(x: Sequence[Sequence[float]]) -> Tuple[List[List[float]], int]:
    """2-row Hi+Lo dynamic per-token FP8_143 quantization (mirrors dsv41_bf16_to_f8_hilo_gaudi2.c)."""
    x_q: List[List[float]] = []
    codes: List[int] = []
    for row in x:
        amax = max(abs(v) for v in row)
        if amax <= 1e-30:
            x_q.append([0.0] * len(row))
            continue
        sc = amax / FP8_143_MAX
        inv = 1.0 / sc
        qr = []
        for v in row:
            sv = v * inv
            ch = float_to_fp8_143_byte(sv)
            vh = fp8_143_byte_to_float(ch)
            cl = float_to_fp8_143_byte((sv - vh) * 16.0)
            vl = fp8_143_byte_to_float(cl)
            codes.append(ch)
            codes.append(cl)
            qr.append((vh + 0.0625 * vl) * sc)
        x_q.append(qr)
    assert_no_e15_poison(codes, "act_hilo_fp8_143")
    return x_q, 0


def compute_error_metrics(y_ref: Sequence[Sequence[float]], y_got: Sequence[Sequence[float]]) -> Dict[str, float]:
    """Non-canceling Rule 18 error metrics: rel_l2, row_max_rel_l2, max_abs, p99_abs, cosine, top1_flip_rate."""
    sq_err = 0.0
    sq_ref = 0.0
    dot = 0.0
    sq_got = 0.0
    max_abs = 0.0
    row_max_rel = 0.0
    abs_errs: List[float] = []
    flips = 0
    for rr, gr in zip(y_ref, y_got):
        r_err = 0.0
        r_ref = 0.0
        top_r = max(range(len(rr)), key=lambda j: rr[j])
        top_g = max(range(len(gr)), key=lambda j: gr[j])
        if top_r != top_g:
            flips += 1
        for a, b in zip(rr, gr):
            d = a - b
            ad = abs(d)
            abs_errs.append(ad)
            if ad > max_abs:
                max_abs = ad
            sq_err += d * d
            sq_ref += a * a
            sq_got += b * b
            dot += a * b
            r_err += d * d
            r_ref += a * a
        rrel = math.sqrt(r_err) / (math.sqrt(r_ref) + 1e-30)
        if rrel > row_max_rel:
            row_max_rel = rrel
    abs_errs.sort()
    p99 = abs_errs[min(len(abs_errs) - 1, int(0.99 * len(abs_errs)))] if abs_errs else 0.0
    rel_l2 = math.sqrt(sq_err) / (math.sqrt(sq_ref) + 1e-30)
    cos = dot / (math.sqrt(sq_ref) * math.sqrt(sq_got) + 1e-30)
    return {
        "rel_l2": round(rel_l2, 6),
        "row_max_rel_l2": round(row_max_rel, 6),
        "max_abs_err": round(max_abs, 6),
        "p99_abs_err": round(p99, 6),
        "cosine": round(cos, 7),
        "top1_flip_rate": round(flips / max(1, len(y_ref)), 6),
    }


def evaluate_smoothquant_pair(
    x_calib: Sequence[Sequence[float]],
    x_eval: Sequence[Sequence[float]],
    w: Sequence[Sequence[float]],
    alpha: float = 0.5,
    clip_headroom: float = 0.90,
    pot_act_scale: bool = False,
) -> Dict[str, object]:
    """Calibrate on x_calib, validate algebraic identity + 4 quantized arms on held-out x_eval."""
    if not (0.5 <= clip_headroom <= 1.0):
        raise ValueError(f"clip_headroom must be in [0.5, 1.0], got {clip_headroom}")
    xa_max = _col_abs_max(x_calib)
    wa_max = _col_abs_max(w)
    scales = compute_smoothquant_scales(xa_max, wa_max, alpha=alpha)

    x_eval_fold = [[v / s for v, s in zip(row, scales)] for row in x_eval]
    w_fold = [[v * s for v, s in zip(row, scales)] for row in w]

    y_ref = _matmul_xwt(x_eval, w)
    y_fold_fp32 = _matmul_xwt(x_eval_fold, w_fold)
    id_err = compute_error_metrics(y_ref, y_fold_fp32)["rel_l2"]
    if id_err > 1e-5:
        raise AssertionError(f"SmoothQuant algebraic identity violated: rel_l2={id_err}")

    # Static activation scales measured strictly from x_calib (NOT x_eval — zero leakage!)
    def pick_act_scale(mat: Sequence[Sequence[float]]) -> float:
        peak = max(max(abs(v) for v in r) for r in mat)
        if peak <= 1e-30:
            return 1.0
        if pot_act_scale:
            p = g2m_pot_exp_240(peak / clip_headroom)
            return 2.0 ** p
        return peak / (FP8_143_MAX * clip_headroom)

    x_calib_fold = [[v / s for v, s in zip(row, scales)] for row in x_calib]
    s_naive = pick_act_scale(x_calib)
    s_sq = pick_act_scale(x_calib_fold)

    w_q_naive, _, p_wn = quant_weight_pc_pot(w)
    x_q_naive, clip_naive, sub_naive, uf_naive, p_xn = quant_act_static_1pass(x_eval, s_naive)
    y_naive = _matmul_xwt(x_q_naive, w_q_naive)

    w_q_sq, _, p_ws = quant_weight_pc_pot(w_fold)
    x_q_sq, clip_sq, sub_sq, uf_sq, p_xs = quant_act_static_1pass(x_eval_fold, s_sq)
    y_sq = _matmul_xwt(x_q_sq, w_q_sq)

    x_q_hilo, p_xh = quant_act_hilo_dyn(x_eval)
    y_hilo = _matmul_xwt(x_q_hilo, w_q_naive)

    poison_total = p_wn + p_xn + p_ws + p_xs + p_xh
    return {
        "alpha": alpha,
        "pot_act_scale": pot_act_scale,
        "clip_headroom": clip_headroom,
        "identity_rel_l2": id_err,
        "x_scale_naive": s_naive,
        "x_scale_sq": s_sq,
        "scale_min": round(min(scales), 6),
        "scale_max": round(max(scales), 6),
        "e15_poison_count": poison_total,
        "scales": scales,
        "arms": {
            "naive_1pass_fp8_static": {
                **compute_error_metrics(y_ref, y_naive),
                "static_clip_rate": round(clip_naive, 6),
                "subnorm_rate": round(sub_naive, 6),
                "underflow_rate": round(uf_naive, 6),
            },
            "sq_1pass_fp8_static": {
                **compute_error_metrics(y_ref, y_sq),
                "static_clip_rate": round(clip_sq, 6),
                "subnorm_rate": round(sub_sq, 6),
                "underflow_rate": round(uf_sq, 6),
            },
            "hilo_2row_fp8_dyn": compute_error_metrics(y_ref, y_hilo),
        },
    }


# ---------------------------------------------------------------------------
# Read-only G2MW0001 (.g2w) header compatibility inspector
# ---------------------------------------------------------------------------

def inspect_g2w_dense_headers(path: pathlib.Path, max_layers: int = 40) -> Dict[str, object]:
    """Read-only audit of a G2MW0001 weight pack for SmoothQuant Dense eligibility."""
    with path.open("rb") as fp:
        magic = fp.read(8)
        if magic != b"G2MW0001":
            raise ValueError(f"{path}: bad magic {magic!r} (expected b'G2MW0001')")
        hlen = struct.unpack("<Q", fp.read(8))[0]
        if hlen > (64 << 20):
            raise ValueError(f"{path}: header too large ({hlen} B)")
        hdr = json.loads(fp.read(hlen).decode("utf-8"))
    tensors = hdr.get("tensors", {})
    found: Dict[str, Dict[str, object]] = {}
    missing: List[str] = []
    expected_keys = [
        "attn_norm", "ffn_norm", "attn.q_norm", "attn.kv_norm",
        "attn.wq_a.w", "attn.wq_a.s", "attn.wkv.w", "attn.wkv.s",
        "attn.wq_b.w", "attn.wq_b.s", "attn.wo_a.w", "attn.wo_a.s",
        "attn.wo_b.w", "attn.wo_b.s", "shared.w13.w", "shared.w13.s",
        "shared.w2.w", "shared.w2.s",
    ]
    for l in range(max_layers):
        for k in expected_keys:
            name = f"l{l}.{k}"
            if name in tensors:
                if l == 0:
                    t = tensors[name]
                    found[name] = {
                        "dtype": t["dtype"],
                        "shape": t["shape"],
                        "bytes": t["bytes"],
                        "aligned_128": (t["offset"] % 128 == 0),
                    }
            else:
                missing.append(name)
    # Check optional indexer / compressor tensors
    idx_cnt = sum(1 for k in tensors if k.endswith(".idx.wq_b.w") and k.startswith("l"))
    comp_cnt = sum(1 for k in tensors if k.endswith(".comp.wkv") and k.startswith("l"))
    return {
        "file": path.name,
        "format": hdr.get("format"),
        "data_bytes": hdr.get("data_bytes"),
        "total_tensors": len(tensors),
        "dense_keys_missing_count": len(missing),
        "dense_keys_missing_sample": missing[:10],
        "idx_wq_b_layers": idx_cnt,
        "comp_wkv_layers": comp_cnt,
        "layer0_schema": found,
        "eligibility_matrix": [
            {
                "name": s.name,
                "out_dim": s.out_dim,
                "in_dim": s.in_dim,
                "predecessor": s.predecessor,
                "fold_mode": s.fold_mode,
            }
            for s in DSV41_DENSE_SPECS
        ],
    }


def calibrate_from_npz(
    npz_path: pathlib.Path,
    alphas: Sequence[float],
    clip_headroom: float,
    out_json: pathlib.Path,
) -> int:
    """Optional NumPy path to calibrate real captured activation/weight tensors (.npz)."""
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError("NumPy is required for --calibrate-npz") from exc

    data = np.load(str(npz_path))
    for req in ("x_calib", "x_eval", "weight"):
        if req not in data:
            raise ValueError(f"{npz_path}: missing required array '{req}'")
    x_cal = np.asarray(data["x_calib"], dtype=np.float32)
    x_ev = np.asarray(data["x_eval"], dtype=np.float32)
    w = np.asarray(data["weight"], dtype=np.float32)
    if x_cal.ndim != 2 or x_ev.ndim != 2 or w.ndim != 2:
        raise ValueError("x_calib, x_eval, weight must all be 2D matrices")
    if x_cal.shape[1] != w.shape[1] or x_ev.shape[1] != w.shape[1]:
        raise ValueError(f"K dim mismatch: x_cal={x_cal.shape}, x_ev={x_ev.shape}, w={w.shape}")

    def quant_fp8_143_np(arr: np.ndarray) -> np.ndarray:
        # Exact IEEE FP8_143 (max=240.0, E=15 forbidden) vectorized quantize via LUT
        lut = np.array(FP8_143_LUT[:0x78], dtype=np.float32)
        sgn = np.sign(arr)
        ax = np.clip(np.abs(np.nan_to_num(arr, nan=0.0, posinf=FP8_143_MAX, neginf=0.0)), 0.0, FP8_143_MAX)
        idx = np.searchsorted(lut, ax, side="left")
        idx = np.clip(idx, 0, len(lut) - 1)
        prev = np.maximum(0, idx - 1)
        use_prev = (ax - lut[prev]) < (lut[idx] - ax)
        best = np.where(use_prev, lut[prev], lut[idx])
        return best * sgn

    xa_max = np.max(np.abs(x_cal), axis=0)
    wa_max = np.max(np.abs(w), axis=0)
    y_ref = x_ev @ w.T
    results = []
    for a in alphas:
        scales = np.array(
            compute_smoothquant_scales(xa_max.tolist(), wa_max.tolist(), alpha=float(a)),
            dtype=np.float32,
        )
        xc_f = x_cal / scales[None, :]
        xe_f = x_ev / scales[None, :]
        w_f = w * scales[None, :]
        y_id = xe_f @ w_f.T
        id_rel = float(np.linalg.norm(y_ref - y_id) / (np.linalg.norm(y_ref) + 1e-30))
        if id_rel > 1e-4:
            raise AssertionError(f"NumPy SmoothQuant identity error {id_rel}")

        def q_w_pc(mat: np.ndarray) -> np.ndarray:
            peaks = np.max(np.abs(mat), axis=1)
            sc = np.array([2.0 ** g2m_pot_exp_240(float(pk)) if pk > 1e-30 else 1.0 for pk in peaks], dtype=np.float32)
            return quant_fp8_143_np(mat / sc[:, None]) * sc[:, None]

        s_sq = float(np.max(np.abs(xc_f)) / (FP8_143_MAX * clip_headroom))
        if not math.isfinite(s_sq) or s_sq <= 0.0:
            s_sq = 1.0
        clipped = float(np.mean(np.abs(xe_f / s_sq) > FP8_143_MAX))
        xe_q = quant_fp8_143_np(xe_f / s_sq) * s_sq
        w_q = q_w_pc(w_f)
        y_sq = xe_q @ w_q.T
        rel = float(np.linalg.norm(y_ref - y_sq) / (np.linalg.norm(y_ref) + 1e-30))
        row_rel = float(np.max(np.linalg.norm(y_ref - y_sq, axis=1) / (np.linalg.norm(y_ref, axis=1) + 1e-30)))
        cos = float(np.sum(y_ref * y_sq) / (np.linalg.norm(y_ref) * np.linalg.norm(y_sq) + 1e-30))
        flips = float(np.mean(np.argmax(y_ref, axis=1) != np.argmax(y_sq, axis=1)))
        results.append({
            "alpha": float(a),
            "identity_rel_l2": id_rel,
            "x_scale_sq": s_sq,
            "static_clip_rate": clipped,
            "rel_l2": rel,
            "row_max_rel_l2": row_rel,
            "cosine": cos,
            "top1_flip_rate": flips,
            "scales": scales.tolist(),
        })
    best = min(results, key=lambda r: r["rel_l2"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"best_alpha": best["alpha"], "sweep": results}, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] calibrated {npz_path.name}: best alpha={best['alpha']} rel_l2={best['rel_l2']:.6f} -> {out_json}")
    return 0


# ---------------------------------------------------------------------------
# Built-in self-test with synthetic outlier matrix + 6 prove-RED fault checks
# ---------------------------------------------------------------------------

def _make_outlier_test_data(
    seed: int = 42,
    m_cal: int = 32,
    m_ev: int = 16,
    n: int = 32,
    k: int = 64,
    outlier_fac: float = 50.0,
    w_outlier_scale: float = 0.25,
):
    rng = random.Random(seed)
    outlier_cols = {3, 17, 41, 58}

    def gen_x(rows: int) -> List[List[float]]:
        out = []
        for _ in range(rows):
            row = []
            for j in range(k):
                base = rng.gauss(0.0, 0.4)
                if j in outlier_cols:
                    base *= outlier_fac
                row.append(base)
            out.append(row)
        return out

    w = [[rng.gauss(0.0, 0.15) for _ in range(k)] for _ in range(n)]
    for o in range(n):
        for j in outlier_cols:
            w[o][j] *= w_outlier_scale
    return gen_x(m_cal), gen_x(m_ev), w


def run_self_test() -> int:
    # 1. Exact Gaudi2 FP8_143 codec boundary checks
    assert abs(fp8_143_byte_to_float(0x77) - 240.0) < 1e-6
    assert abs(fp8_143_byte_to_float(0xF7) + 240.0) < 1e-6
    assert math.isnan(fp8_143_byte_to_float(0x78))
    assert math.isnan(fp8_143_byte_to_float(0x7F))
    assert math.isnan(fp8_143_byte_to_float(0xF8))
    assert float_to_fp8_143_byte(448.0) == 0x77
    assert float_to_fp8_143_byte(-448.0) == 0xF7
    assert float_to_fp8_143_byte(float("nan")) == 0x00
    assert g2m_pot_exp_240(240.0) == 0
    assert g2m_pot_exp_240(241.0) == 1
    assert g2m_pot_exp_240(120.0) == -1

    # 2A. Textbook INT8 SmoothQuant sanity check (uniform linear grid: 50x outlier, attenuated W_out=0.02 -> >=5x win!)
    x_cal_i8, x_ev_i8, w_i8 = _make_outlier_test_data(outlier_fac=50.0, w_outlier_scale=0.02)
    sc_i8 = compute_smoothquant_scales(_col_abs_max(x_cal_i8), _col_abs_max(w_i8), alpha=0.5)
    xc_i8_f = [[v / s for v, s in zip(r, sc_i8)] for r in x_cal_i8]
    xe_i8_f = [[v / s for v, s in zip(r, sc_i8)] for r in x_ev_i8]
    w_i8_f = [[v * s for v, s in zip(r, sc_i8)] for r in w_i8]
    y_i8_ref = _matmul_xwt(x_ev_i8, w_i8)
    s_i8_n = max(max(abs(v) for v in r) for r in x_cal_i8) / (127.0 * 0.80)
    s_i8_s = max(max(abs(v) for v in r) for r in xc_i8_f) / (127.0 * 0.80)
    i8_naive = compute_error_metrics(y_i8_ref, quant_int8_symmetric_ref(x_ev_i8, w_i8, s_i8_n))["rel_l2"]
    i8_sq = compute_error_metrics(y_i8_ref, quant_int8_symmetric_ref(xe_i8_f, w_i8_f, s_i8_s))["rel_l2"]
    assert i8_sq * 5.0 < i8_naive, f"INT8 SmoothQuant failed >=5x check: sq={i8_sq} vs naive={i8_naive}"

    # 2B. IEEE FP8_143 (E4M3-bias7) extreme 5000x outlier physics test:
    #     FP8_143 is log-spaced, so SmoothQuant's primary win is collapsing subnormal/underflow
    #     flush rates (>=10x reduction), NOT beating the ~0.036-0.055 3-bit mantissa floor!
    x_cal, x_ev, w = _make_outlier_test_data(outlier_fac=5000.0, w_outlier_scale=0.25)
    sweep = {}
    for a in (0.0, 0.3, 0.5, 0.7):
        res = evaluate_smoothquant_pair(x_cal, x_ev, w, alpha=a, clip_headroom=0.90, pot_act_scale=False)
        assert res["e15_poison_count"] == 0
        assert res["identity_rel_l2"] < 1e-5
        sweep[a] = res
    r5 = sweep[0.5]
    an = r5["arms"]["naive_1pass_fp8_static"]
    asq = r5["arms"]["sq_1pass_fp8_static"]
    ah = r5["arms"]["hilo_2row_fp8_dyn"]
    assert asq["subnorm_rate"] * 10.0 < an["subnorm_rate"], f"FP8 subnormal rescue too weak: {asq} vs {an}"
    assert asq["underflow_rate"] * 10.0 < an["underflow_rate"], f"FP8 underflow rescue too weak: {asq} vs {an}"
    assert asq["cosine"] > 0.995, asq
    # Honest physics check: 2-row Hi+Lo strictly beats 1-pass FP8_143 mantissa floor
    assert ah["rel_l2"] < asq["rel_l2"], f"Expected Hi+Lo < 1-pass SQ: hilo={ah} vs sq={asq}"

    # 2C. Sink-outlier calibration -> normal eval tokens (PoT static fp8_bias.a fold path)
    rng = random.Random(42)
    oc = {3, 17}
    xc_sink = [
        [(rng.choice((-1.0, 1.0)) * 4000.0) if (r < 4 and j in oc) else rng.gauss(0.0, 0.4) for j in range(64)]
        for r in range(32)
    ]
    xe_norm = [[rng.gauss(0.0, 0.4) for _ in range(64)] for _ in range(16)]
    w_norm = [[rng.gauss(0.0, 0.15) for _ in range(64)] for _ in range(32)]
    r_sink = evaluate_smoothquant_pair(xc_sink, xe_norm, w_norm, alpha=0.5, clip_headroom=0.90, pot_act_scale=False)
    r_sink_pot = evaluate_smoothquant_pair(xc_sink, xe_norm, w_norm, alpha=0.5, clip_headroom=0.90, pot_act_scale=True)
    assert r_sink["arms"]["sq_1pass_fp8_static"]["rel_l2"] < r_sink["arms"]["naive_1pass_fp8_static"]["rel_l2"], r_sink
    assert r_sink["e15_poison_count"] == 0 and r_sink_pot["e15_poison_count"] == 0

    # 3. Synthetic G2MW0001 header roundtrip inspection
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "mock_shared.g2w"
        hdr = {
            "format": "g2m-weights-1",
            "data_start": 4096,
            "data_bytes": 1024,
            "tensors": {
                "l0.attn_norm": {"dtype": "bf16", "shape": [5120], "offset": 0, "bytes": 10240},
                "l0.attn.wq_a.w": {"dtype": "u8", "shape": [5120, 1280], "offset": 0, "bytes": 6553600},
                "l0.idx.wq_b.w": {"dtype": "u8", "shape": [1280, 4096], "offset": 0, "bytes": 5242880},
            },
        }
        hb = json.dumps(hdr).encode("utf-8")
        p.write_bytes(b"G2MW0001" + struct.pack("<Q", len(hb)) + hb)
        info = inspect_g2w_dense_headers(p, max_layers=1)
        assert info["format"] == "g2m-weights-1" and info["idx_wq_b_layers"] == 1

    # 4. PROVE-RED 1..7 (every injected defect MUST raise ValueError)
    red_cases = [
        ("zero_scale", lambda: validate_scales([1.0, 0.0, 1.0], 3)),
        ("nan_scale", lambda: validate_scales([1.0, float("nan"), 1.0], 3)),
        ("neg_scale", lambda: validate_scales([1.0, -2.0, 1.0], 3)),
        ("huge_scale", lambda: validate_scales([1.0, 1e12, 1.0], 3)),
        ("e15_poison_0x78", lambda: assert_no_e15_poison([0x00, 0x38, 0x78])),
        ("e15_poison_0xF8", lambda: assert_no_e15_poison([0x77, 0xF8])),
        ("shape_mismatch", lambda: _matmul_xwt([[1.0, 2.0]], [[1.0, 2.0, 3.0]])),
    ]
    for name, fn in red_cases:
        caught = False
        try:
            fn()
        except ValueError:
            caught = True
        assert caught, f"PROVE-RED FAILED: {name} was not rejected!"

    # 5. g2m-sq-calib-1 forbidden op & PoT helper checks
    pot_s = quantize_scales_pot([0.3, 1.0, 3.1, 7.9], min_scale=0.0625, max_scale=16.0)
    assert pot_s == [0.25, 1.0, 4.0, 8.0], pot_s
    for bad_op in ("shared.w2", "sh_w2", "moe_w2", "w3"):
        caught = False
        try:
            parse_sq_ops_spec(f"{bad_op}:0,1")
        except ValueError:
            caught = True
        assert caught, f"PROVE-RED FAILED: forbidden op {bad_op} was not rejected!"
    parsed_ops = parse_sq_ops_spec("wqkv:2,8,14;wq_b:1-3")
    assert parsed_ops == {"wqkv": [2, 8, 14], "wq_b": [1, 2, 3]}, parsed_ops

    print(
        f"[PASS] smoothquant_calibrate --self-test: identity={r5['identity_rel_l2']:.2e}, "
        f"INT8(50x): {i8_naive:.5f}->{i8_sq:.5f}, "
        f"FP8(5000x): subnorm {an['subnorm_rate']:.3f}->{asq['subnorm_rate']:.3f} "
        f"underflow {an['underflow_rate']:.3f}->{asq['underflow_rate']:.3f} "
        f"(naive={an['rel_l2']:.5f}, sq0.5={asq['rel_l2']:.5f}, hilo={ah['rel_l2']:.5f}, cos={asq['cosine']:.6f}), "
        f"sink->normal: {r_sink['arms']['naive_1pass_fp8_static']['rel_l2']:.5f}->"
        f"{r_sink['arms']['sq_1pass_fp8_static']['rel_l2']:.5f} "
        f"(pot={r_sink_pot['arms']['sq_1pass_fp8_static']['rel_l2']:.5f}), "
        f"e15=0, G2MW0001 OK, {len(red_cases)}/{len(red_cases)} prove-RED caught"
    )
    return 0


_ALLOWED_SQ_OPS = {"wqkv", "wq_b", "wo_b"}
_SQ_OP_ALIASES = {"wqb": "wq_b", "wob": "wo_b"}


def quantize_scales_pot(
    scales: Sequence[float],
    min_scale: float = 0.03125,
    max_scale: float = 32.0,
) -> List[float]:
    """Round positive scales to nearest power-of-two 2^p (0 MXFP8/BF16 mantissa scrambling)."""
    out: List[float] = []
    for s in scales:
        sc = max(min_scale, min(max_scale, float(s)))
        p = int(round(math.log2(sc)))
        v = math.ldexp(1.0, p)
        v = max(min_scale, min(max_scale, v))
        out.append(v)
    return out


def parse_sq_ops_spec(spec: str) -> Dict[str, List[int]]:
    """Parse 'wqkv:2,8,14;wq_b:0-39' into {op: sorted_unique_layers}. Fail-closed on unsafe ops."""
    out: Dict[str, List[int]] = {}
    for item in spec.split(";"):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"invalid --ops item '{item}' (expected op:layers)")
        raw_op, raw_layers = item.split(":", 1)
        op = _SQ_OP_ALIASES.get(raw_op.strip().lower(), raw_op.strip().lower())
        if op not in _ALLOWED_SQ_OPS:
            raise ValueError(
                f"fail-closed: forbidden/unsupported SmoothQuant op '{raw_op}' "
                f"(allowed: {sorted(_ALLOWED_SQ_OPS)}; shared.w2/W3/moe_w2 strictly forbidden)"
            )
        layers: set[int] = set()
        for tok in raw_layers.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok == "all":
                layers.update(range(40))
            elif "-" in tok:
                a_s, b_s = tok.split("-", 1)
                a, b = int(a_s), int(b_s)
                if a < 0 or b >= 40 or a > b:
                    raise ValueError(f"invalid layer range '{tok}' for op '{op}'")
                layers.update(range(a, b + 1))
            else:
                li = int(tok)
                if li < 0 or li >= 40:
                    raise ValueError(f"layer index out of range 0..39: {li}")
                layers.add(li)
        if layers:
            out[op] = sorted(out.get(op, []) + [x for x in layers if x not in out.get(op, [])])
    return out


def _e4m3fn_lut_np(np):
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 15 and m == 7:
            lut[b] = 0.0
        elif e == 0:
            lut[b] = s * (m / 8.0) * (2.0 ** -6)
        else:
            lut[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut


def _mxfp8_in_chan_amax(f, data_off: int, ts: Dict, base_key: str, np, lut) -> "object":
    """Return float32 [K] per-input-channel max(|W|) for a Gaudi2 [K, N] MXFP8 tensor in G2MW0001."""
    tw = ts[base_key + ".w"]
    ts_s = ts[base_key + ".s"]
    shape_w = tw["shape"]  # Gaudi2 layout: [K, N] (256-col interleaved along N; max over N is permutation-invariant!)
    f.seek(data_off + tw["offset"])
    w_raw = np.frombuffer(f.read(tw["bytes"]), dtype=np.uint8)
    f.seek(data_off + ts_s["offset"])
    s_raw = np.frombuffer(f.read(ts_s["bytes"]), dtype=np.uint8)
    if len(shape_w) == 2:
        k_dim, n_dim = int(shape_w[0]), int(shape_w[1])
        w_u8 = w_raw.reshape(k_dim // 32, 32, n_dim)
        s_u8 = s_raw.reshape(k_dim // 32, 1, n_dim)
        w_max = np.abs(lut[w_u8]) * np.ldexp(np.ones(1, dtype=np.float32), s_u8.astype(np.int32) - 127)
        return w_max.max(axis=2).reshape(k_dim).astype(np.float32)
    raise ValueError(f"unsupported MXFP8 rank for {base_key}: {shape_w}")


def _bf16_in_chan_amax(f, data_off: int, ts: Dict, key: str, np) -> "object":
    t = ts[key]
    shape = t["shape"]
    if len(shape) != 2:
        raise ValueError(f"expected 2D BF16 weight for {key}, got {shape}")
    f.seek(data_off + t["offset"])
    u16 = np.frombuffer(f.read(t["bytes"]), dtype=np.uint16).reshape(int(shape[0]), int(shape[1]))
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return np.abs(f32).max(axis=0).astype(np.float32)


def calibrate_from_g2w_chan_amax(
    chan_amax_path: pathlib.Path,
    g2w_path: pathlib.Path,
    ops_spec: str,
    alpha: float,
    mode: str,
    min_scale: float,
    max_scale: float,
    out_json: pathlib.Path,
) -> int:
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise RuntimeError("numpy is required for --calibrate-g2w-chan-amax") from exc

    if mode not in ("pot", "continuous"):
        raise ValueError(f"invalid --mode '{mode}' (expected pot|continuous)")
    ops = parse_sq_ops_spec(ops_spec)
    if not ops:
        raise ValueError("--ops produced empty op/layer set")

    cam = json.loads(chan_amax_path.read_text(encoding="utf-8"))
    tensors = cam["tensors"]

    with g2w_path.open("rb") as f:
        magic = f.read(8)
        if magic != b"G2MW0001":
            raise ValueError(f"unexpected .g2w magic {magic!r}")
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        data_off = int(hdr["data_start"])
        ts = hdr["tensors"]
        lut = _e4m3fn_lut_np(np)

        layers_out: Dict[str, Dict[str, List[float]]] = {}
        summary_rows: List[Dict[str, object]] = []

        for op, layer_ids in ops.items():
            for li in layer_ids:
                tkey = f"l{li}.{op}"
                if tkey not in tensors:
                    raise KeyError(f"missing '{tkey}' in {chan_amax_path}")
                x_am = np.asarray(tensors[tkey], dtype=np.float32)
                if op == "wqkv":
                    w_am = np.maximum(
                        _mxfp8_in_chan_amax(f, data_off, ts, f"l{li}.attn.wq_a", np, lut),
                        _mxfp8_in_chan_amax(f, data_off, ts, f"l{li}.attn.wkv", np, lut),
                    )
                    for ck in (f"l{li}.comp.wkv", f"l{li}.comp.wgate", f"l{li}.idx.wproj"):
                        if ck in ts:
                            w_am = np.maximum(w_am, _bf16_in_chan_amax(f, data_off, ts, ck, np))
                elif op == "wq_b":
                    w_am = _mxfp8_in_chan_amax(f, data_off, ts, f"l{li}.attn.wq_b", np, lut)
                    idx_key = f"l{li}.idx.wq_b"
                    if (idx_key + ".w") in ts:
                        w_am = np.maximum(w_am, _mxfp8_in_chan_amax(f, data_off, ts, idx_key, np, lut))
                elif op == "wo_b":
                    w_am = _mxfp8_in_chan_amax(f, data_off, ts, f"l{li}.attn.wo_b", np, lut)
                else:
                    raise ValueError(f"unsupported op '{op}'")

                s_cont = compute_smoothquant_scales(
                    x_am.tolist(), w_am.tolist(), alpha=alpha, min_scale=min_scale, max_scale=max_scale
                )
                s_use = quantize_scales_pot(s_cont, min_scale=min_scale, max_scale=max_scale) if mode == "pot" else s_cont
                validate_scales(s_use, len(x_am), min_scale=1e-4, max_scale=1e4, label=tkey)
                s_arr = np.asarray(s_use, dtype=np.float32)
                x_before_ratio = float(x_am.max() / max(float(np.median(x_am)), 1e-6))
                x_after = x_am / s_arr
                x_after_ratio = float(x_after.max() / max(float(np.median(x_after)), 1e-6))
                w_after = w_am * s_arr
                w_before_ratio = float(w_am.max() / max(float(np.median(w_am)), 1e-6))
                w_after_ratio = float(w_after.max() / max(float(np.median(w_after)), 1e-6))

                layers_out.setdefault(str(li), {})[op] = [float(v) for v in s_use]
                row = {
                    "layer": li,
                    "op": op,
                    "dim": len(s_use),
                    "x_ratio_before": round(x_before_ratio, 3),
                    "x_ratio_after": round(x_after_ratio, 3),
                    "w_ratio_before": round(w_before_ratio, 3),
                    "w_ratio_after": round(w_after_ratio, 3),
                    "s_min": float(s_arr.min()),
                    "s_max": float(s_arr.max()),
                }
                summary_rows.append(row)
                print(
                    f"  [SQ] l{li:02d}.{op:<4s} dim={len(s_use):4d} mode={mode:<10s} "
                    f"X_ratio {x_before_ratio:6.2f}->{x_after_ratio:6.2f} "
                    f"W_ratio {w_before_ratio:5.2f}->{w_after_ratio:5.2f} "
                    f"s=[{float(s_arr.min()):.5g}, {float(s_arr.max()):.5g}]"
                )

    payload = {
        "format": "g2m-sq-calib-1",
        "mode": mode,
        "alpha": alpha,
        "min_scale": min_scale,
        "max_scale": max_scale,
        "total_calib_tokens": int(cam.get("total_tokens", 0)),
        "ops_spec": ops_spec,
        "summary": summary_rows,
        "layers": layers_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[SQ] Wrote {len(summary_rows)} op-layer folds -> {out_json}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline SmoothQuant static-fold calibrator for Gaudi2 FP8_143")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit tests + prove-RED")
    ap.add_argument("--inspect-g2w", type=pathlib.Path, default=None, help="Read-only G2MW0001 dense header audit")
    ap.add_argument("--calibrate-npz", type=pathlib.Path, default=None, help="Calibrate real .npz (x_calib, x_eval, weight)")
    ap.add_argument("--calibrate-g2w-chan-amax", type=pathlib.Path, default=None,
                    help="Calibrate g2m-sq-calib-1 JSON from chan_amax_40l.json + --g2w")
    ap.add_argument("--g2w", type=pathlib.Path, default=None, help="Path to dsv41_shared.g2w (for --calibrate-g2w-chan-amax)")
    ap.add_argument("--ops", type=str, default="wqkv:2,8,14",
                    help="Semicolon-separated op:layers spec (allowed ops: wqkv, wq_b, wo_b)")
    ap.add_argument("--alpha", type=float, default=0.5, help="SmoothQuant migration exponent alpha in [0, 1]")
    ap.add_argument("--mode", type=str, default="pot", choices=("pot", "continuous"),
                    help="Scale quantization mode: pot (lossless MXFP8 mantissa) or continuous")
    ap.add_argument("--min-scale", type=float, default=0.03125, help="Minimum smoothing scale clamp")
    ap.add_argument("--max-scale", type=float, default=32.0, help="Maximum smoothing scale clamp")
    ap.add_argument("--alphas", type=str, default="0.3,0.4,0.5,0.6,0.7", help="Comma-separated alpha sweep")
    ap.add_argument("--clip-headroom", type=float, default=0.90, help="Target fraction of 240.0 on calib max")
    ap.add_argument("--out-json", type=pathlib.Path, default=None, help="Output JSON path")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.inspect_g2w:
        info = inspect_g2w_dense_headers(args.inspect_g2w)
        txt = json.dumps(info, indent=2) + "\n"
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(txt, encoding="utf-8")
        print(txt)
        return 0

    if args.calibrate_g2w_chan_amax:
        if not args.g2w or not args.out_json:
            ap.error("--g2w and --out-json are required with --calibrate-g2w-chan-amax")
        return calibrate_from_g2w_chan_amax(
            args.calibrate_g2w_chan_amax, args.g2w, args.ops,
            args.alpha, args.mode, args.min_scale, args.max_scale, args.out_json,
        )

    if args.calibrate_npz:
        if not args.out_json:
            ap.error("--out-json is required with --calibrate-npz")
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        return calibrate_from_npz(args.calibrate_npz, alphas, args.clip_headroom, args.out_json)

    ap.error("Specify --self-test, --inspect-g2w, --calibrate-npz, or --calibrate-g2w-chan-amax")


if __name__ == "__main__":
    raise SystemExit(main())
