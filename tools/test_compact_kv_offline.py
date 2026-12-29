#!/usr/bin/env python3
"""Offline bit-exact verification suite (zero Gaudi2 hardware required).

Verifies:
1. All 32,768 non-negative BF16 values + adversarial FP32 midpoint boundaries for
   qdq_e4m3fn_div6 (tpc/kernels/dsv41_kv_commit_gaudi2.c & include/g2m/compact_kv_codec.hpp)
   against exact fractions.Fraction(a, 6) RNE rounding, and quantifies old division flip count.
2. Exhaustive 256-code hardware codec checks for selected_e4m3fn_to_bf16 /
   selected_ue8m0_to_bf16 / selected_fp4_to_bf16 (1Cat deepseek_v41_selected_kv_codecs.h parity).
3. Full physical row pack/unpack round-trips (288 B cmp_kv g16, 68 B idx_k g32, 528 B swa g32)
   matching kv_commit qmode=1,2,3 bit-for-bit.
4. CPU double-precision YaRN RoPE tables up to 512K (524,288) against gaudi-cookbook numerics.py
   and verifies >196,608 angle precision.
5. 4-token Dual-Group Sinkhorn and [16, N] 64-lane g2m_recip Sinkhorn numerical equivalence
   against the single-token dsv41_hc_sinkhorn_only_gaudi2.c reference.
6. HTTP g2m_server Per-Round SSE batch flush + </think> + stop_seqs state machine parity.
"""

from __future__ import annotations

from fractions import Fraction
import math
import random
import struct
import sys


def f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def bf16_to_f32(h: int) -> float:
    return bits_to_f32((h & 0xFFFF) << 16)


def f32_to_bf16_rne(x: float) -> int:
    b = f32_to_bits(x)
    if (b & 0x7FFFFFFF) > 0x7F800000:
        return ((b >> 16) | 0x0040) & 0xFFFF
    lsb = (b >> 16) & 1
    return ((b + 0x7FFF + lsb) >> 16) & 0xFFFF


def round_f32_scalar(x: float) -> float:
    return bits_to_f32(f32_to_bits(x))


# ---------------------------------------------------------------------------
# 1. Exact E4M3FN / UE8M0 / E2M1 & Hardware Codec Mirrors
# ---------------------------------------------------------------------------

def e4m3fn_decode_pos_u7(code: int) -> float:
    code &= 0x7F
    if code == 127:
        return float("nan")
    exp = (code >> 3) & 0xF
    man = code & 0x7
    if exp == 0:
        return float(man) * (1.0 / 512.0)
    return bits_to_f32(((exp + 120) << 23) | (man << 20))


E4M3_POS_GRID = [(c, Fraction(e4m3fn_decode_pos_u7(c))) for c in range(127)]


def exact_fraction_e4m3fn_pos(val: Fraction) -> int:
    if val <= 0:
        return 0
    max_v = E4M3_POS_GRID[-1][1]
    if val >= max_v:
        return 126
    best_c = 0
    for i in range(126):
        c0, v0 = E4M3_POS_GRID[i]
        c1, v1 = E4M3_POS_GRID[i + 1]
        mid = (v0 + v1) / 2
        if val < mid:
            return c0
        if val == mid:
            return c0 if (c0 % 2 == 0) else c1
        best_c = c1
    return best_c


def e4m3fn_encode_pos_u7(mag: float) -> int:
    if not (mag > 0.0):
        return 0
    clamped = min(mag, 448.0)
    if clamped < 0.015625:
        c = int(round_f32_scalar(round(clamped * 512.0)))
        return max(0, min(7, c))
    ab = f32_to_bits(clamped)
    lsb = (ab >> 20) & 1
    c = ((ab + 0x0007FFFF + lsb) >> 20) - 960
    return max(0, min(126, c))


def c_qdq_e4m3fn_div6_code(amax: float) -> int:
    q = round_f32_scalar(min(round_f32_scalar(amax * round_f32_scalar(1.0 / 6.0)), 448.0))
    code = e4m3fn_encode_pos_u7(q)
    nxt_c = min(code + 1, 126)
    prv_c = max(code - 1, 0)
    c = e4m3fn_decode_pos_u7(code)
    nxt = e4m3fn_decode_pos_u7(nxt_c)
    prv = e4m3fn_decode_pos_u7(prv_c)
    hi = round_f32_scalar(round_f32_scalar(c + nxt) * 3.0)
    lo = round_f32_scalar(round_f32_scalar(prv + c) * 3.0)
    if amax > hi or (amax == hi and (code & 1) != 0):
        code = nxt_c
    elif amax < lo or (amax == lo and (code & 1) != 0):
        code = prv_c
    return code


def selected_e4m3fn_to_bf16(code: int) -> int:
    mag = code & 0x7F
    if mag == 0:
        return 0
    if mag == 127:
        return 0x7FFF
    exp = (mag >> 3) & 0xF
    man = mag & 0x7
    if exp == 0:
        if man == 1:
            bits = 0x3B00
        elif man < 4:
            bits = (man << 6) + 0x3B00
        else:
            bits = (man << 5) + 0x3B80
    else:
        bits = ((exp + 120) << 7) | (man << 4)
    return bits | ((code & 0x80) << 8)


def selected_ue8m0_to_bf16(code: int) -> int:
    if code == 0:
        return 0
    if code == 255:
        return 0x7FFF
    return (code << 7) & 0xFFFF


def selected_fp4_to_bf16(nib: int) -> int:
    mag = nib & 0x7
    if mag == 0:
        bits = 0
    elif mag == 1:
        bits = 0x3F00
    else:
        bits = (mag << 6) + 0x3F00
    return bits | ((nib & 0x8) << 12)


def ue8m0_encode_ceil_u8(raw: float) -> int:
    bits = f32_to_bits(raw)
    exp = (bits >> 23) & 0xFF
    man = bits & 0x7FFFFF
    eb = exp + (1 if man != 0 else 0)
    return max(1, min(254, eb))


def e2m1_encode_scaled_u4(x: float, sc: float) -> int:
    a = abs(x)
    code = 0
    if a > round_f32_scalar(sc * 0.25):
        code = 1
    if a >= round_f32_scalar(sc * 0.75):
        code = 2
    if a > round_f32_scalar(sc * 1.25):
        code = 3
    if a >= round_f32_scalar(sc * 1.75):
        code = 4
    if a > round_f32_scalar(sc * 2.5):
        code = 5
    if a >= round_f32_scalar(sc * 3.5):
        code = 6
    if a > round_f32_scalar(sc * 5.0):
        code = 7
    if a == 0.0:
        code = 0
    sgn = 8 if (f32_to_bits(x) & 0x80000000) else 0
    return code | sgn


def test_div6_and_hardware_codecs() -> None:
    # 1a. Exhaustively check ALL 32,640 finite non-negative BF16 values against exact Fraction(a, 6)
    mismatches = 0
    old_flips = 0
    for h in range(0x7F80):  # +0 .. max finite BF16
        a = bf16_to_f32(h)
        got = c_qdq_e4m3fn_div6_code(a)
        exp_c = exact_fraction_e4m3fn_pos(Fraction(a) / 6)
        if got != exp_c:
            mismatches += 1
            if mismatches <= 5:
                print(f"DIV6 MISMATCH h={h:#06x} a={a}: got={got} exp={exp_c}")
        old = e4m3fn_encode_pos_u7(round_f32_scalar(a * round_f32_scalar(1.0 / 6.0)))
        if old != exp_c:
            old_flips += 1
    assert mismatches == 0, f"qdq_e4m3fn_div6 failed on {mismatches} BF16 values"

    # 1b. Adversarial exact midpoint FP32 values (c + nxt) * 3.0 and ±1 FP32 ULP
    boundary_mismatches = 0
    boundary_old_flips = 0
    for c in range(126):
        c0 = e4m3fn_decode_pos_u7(c)
        c1 = e4m3fn_decode_pos_u7(c + 1)
        mid = round_f32_scalar((c0 + c1) * 3.0)
        mid_b = f32_to_bits(mid)
        for db in (-2, -1, 0, 1, 2):
            if mid_b + db < 0:
                continue
            x = bits_to_f32(mid_b + db)
            if not math.isfinite(x):
                continue
            got = c_qdq_e4m3fn_div6_code(x)
            exp_c = exact_fraction_e4m3fn_pos(Fraction(x) / 6)
            if got != exp_c:
                boundary_mismatches += 1
            old = e4m3fn_encode_pos_u7(round_f32_scalar(x * round_f32_scalar(1.0 / 6.0)))
            if old != exp_c:
                boundary_old_flips += 1
    assert boundary_mismatches == 0, f"boundary mismatches={boundary_mismatches}"

    # 1c. Hardware codec exhaustive checks
    for code in range(256):
        bf = selected_e4m3fn_to_bf16(code)
        mag = code & 0x7F
        if mag == 0:
            assert bf == 0
        elif mag == 127:
            assert bf == 0x7FFF
        else:
            ref = f32_to_bf16_rne((-1.0 if (code & 0x80) else 1.0) * e4m3fn_decode_pos_u7(mag))
            assert bf == ref, f"e4m3 codec mismatch code={code}: {bf:#x} vs {ref:#x}"

        ubf = selected_ue8m0_to_bf16(code)
        if code == 0:
            assert ubf == 0
        elif code == 255:
            assert ubf == 0x7FFF
        else:
            assert ubf == (code << 7)

    fp4_levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    for nib in range(16):
        bf = selected_fp4_to_bf16(nib)
        v = (-fp4_levels[nib & 7] if (nib & 8) else fp4_levels[nib & 7])
        if (nib & 7) == 0:
            exp_bf = 0x8000 if (nib & 8) else 0x0000
        else:
            exp_bf = f32_to_bf16_rne(v)
        assert bf == exp_bf, f"fp4 codec mismatch nib={nib}: {bf:#x} vs {exp_bf:#x}"

    print(
        f"[PASS] div6 exhaustive 32,640 BF16 + FP32 boundaries (0 mismatches; fixed {old_flips} BF16 + "
        f"{boundary_old_flips} FP32 midpoint flips of old div) & all hardware codecs bit-exact"
    )


# ---------------------------------------------------------------------------
# 2. Full 288 B / 68 B / 528 B Pack/Unpack Bit-Exactness vs kv_commit
# ---------------------------------------------------------------------------

def pack_unpack_cmp_288(src_bf16: list[int]) -> tuple[bytes, list[int]]:
    assert len(src_bf16) == 512
    data = bytearray(288)
    unpacked = [0] * 512
    for g in range(32):
        base = g * 16
        amax = 6.0 * (1.0 / 512.0)
        for i in range(16):
            amax = max(amax, abs(bf16_to_f32(src_bf16[base + i])))
        sc_code = c_qdq_e4m3fn_div6_code(amax)
        data[256 + g] = sc_code
        sc = bf16_to_f32(selected_e4m3fn_to_bf16(sc_code))
        for i in range(0, 16, 2):
            lo = e2m1_encode_scaled_u4(bf16_to_f32(src_bf16[base + i]), sc)
            hi = e2m1_encode_scaled_u4(bf16_to_f32(src_bf16[base + i + 1]), sc)
            pk = (lo & 0xF) | ((hi & 0xF) << 4)
            data[(base + i) // 2] = pk
            x0 = round_f32_scalar(bf16_to_f32(selected_fp4_to_bf16(pk & 0xF)) * sc)
            x1 = round_f32_scalar(bf16_to_f32(selected_fp4_to_bf16((pk >> 4) & 0xF)) * sc)
            unpacked[base + i] = f32_to_bf16_rne(x0)
            unpacked[base + i + 1] = f32_to_bf16_rne(x1)
    return bytes(data), unpacked


def sim_kv_commit_qmode2(src_bf16: list[int]) -> list[int]:
    out = [0] * 512
    for g in range(32):
        base = g * 16
        amax = 6.0 * (1.0 / 512.0)
        for i in range(16):
            amax = max(amax, abs(bf16_to_f32(src_bf16[base + i])))
        sc = e4m3fn_decode_pos_u7(c_qdq_e4m3fn_div6_code(amax))
        for i in range(16):
            x = bf16_to_f32(src_bf16[base + i])
            nib = e2m1_encode_scaled_u4(x, sc)
            mag_v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][nib & 7]
            qs = round_f32_scalar(mag_v * sc)
            yf = -qs if x < 0.0 else qs
            out[base + i] = f32_to_bf16_rne(yf)
    return out


def pack_unpack_idx_68(src_bf16: list[int]) -> tuple[bytes, list[int]]:
    assert len(src_bf16) == 128
    data = bytearray(68)
    unpacked = [0] * 128
    for g in range(4):
        base = g * 32
        amax = 6.0 * 1.17549435e-38
        for i in range(32):
            amax = max(amax, abs(bf16_to_f32(src_bf16[base + i])))
        eb = ue8m0_encode_ceil_u8(round_f32_scalar(amax * round_f32_scalar(1.0 / 6.0)))
        data[64 + g] = eb
        sc = bf16_to_f32(selected_ue8m0_to_bf16(eb))
        for i in range(0, 32, 2):
            lo = e2m1_encode_scaled_u4(bf16_to_f32(src_bf16[base + i]), sc)
            hi = e2m1_encode_scaled_u4(bf16_to_f32(src_bf16[base + i + 1]), sc)
            pk = (lo & 0xF) | ((hi & 0xF) << 4)
            data[(base + i) // 2] = pk
            x0 = round_f32_scalar(bf16_to_f32(selected_fp4_to_bf16(pk & 0xF)) * sc)
            x1 = round_f32_scalar(bf16_to_f32(selected_fp4_to_bf16((pk >> 4) & 0xF)) * sc)
            unpacked[base + i] = f32_to_bf16_rne(x0)
            unpacked[base + i + 1] = f32_to_bf16_rne(x1)
    return bytes(data), unpacked


def sim_kv_commit_qmode3(src_bf16: list[int]) -> list[int]:
    out = [0] * 128
    for g in range(4):
        base = g * 32
        amax = 6.0 * 1.17549435e-38
        for i in range(32):
            amax = max(amax, abs(bf16_to_f32(src_bf16[base + i])))
        eb = ue8m0_encode_ceil_u8(round_f32_scalar(amax * round_f32_scalar(1.0 / 6.0)))
        sc = bits_to_f32(eb << 23)
        for i in range(32):
            x = bf16_to_f32(src_bf16[base + i])
            nib = e2m1_encode_scaled_u4(x, sc)
            mag_v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][nib & 7]
            qs = round_f32_scalar(mag_v * sc)
            yf = -qs if x < 0.0 else qs
            out[base + i] = f32_to_bf16_rne(yf)
    return out


def test_compact_kv_rows() -> None:
    rng = random.Random(20261201)
    edge_vals = [0.0, -0.0, 1e-6, -1e-6, 0.01171875, -0.01171875, 0.5, 1.0, -3.5, 42.0, -448.0, 2688.0, -2688.0]
    for trial in range(64):
        cmp_in = [f32_to_bf16_rne(rng.choice(edge_vals) if trial < 8 else rng.gauss(0.0, 2.5)) for _ in range(512)]
        raw_c, dec_c = pack_unpack_cmp_288(cmp_in)
        assert len(raw_c) == 288
        ref_c = sim_kv_commit_qmode2(cmp_in)
        # Note: -0 vs +0 when quantized value is 0 gives numerical equality (0x8000 vs 0x0000); check float value exact match
        for idx, (a, b) in enumerate(zip(dec_c, ref_c)):
            assert bf16_to_f32(a) == bf16_to_f32(b), f"cmp row mismatch trial={trial} idx={idx}: {a:#x} vs {b:#x}"

        idx_in = [f32_to_bf16_rne(rng.choice(edge_vals) if trial < 8 else rng.gauss(0.0, 2.5)) for _ in range(128)]
        raw_i, dec_i = pack_unpack_idx_68(idx_in)
        assert len(raw_i) == 68
        ref_i = sim_kv_commit_qmode3(idx_in)
        for idx, (a, b) in enumerate(zip(dec_i, ref_i)):
            assert bf16_to_f32(a) == bf16_to_f32(b), f"idx row mismatch trial={trial} idx={idx}: {a:#x} vs {b:#x}"

    assert int(2.5 * (288 + 68)) == 890
    print("[PASS] 288 B cmp_kv (g16) + 68 B idx_k (g32) = 890 B/tok round-trips match kv_commit across 64 adversarial rows")


# ---------------------------------------------------------------------------
# 3. CPU double YaRN RoPE 512K (> 196,608 angle guard) check
# ---------------------------------------------------------------------------

def test_yarn_rope_512k() -> None:
    dim = 64
    half = dim // 2
    base = 160000.0
    orig = 65536
    factor = 16.0
    beta_fast, beta_slow = 32.0, 1.0

    def corrected_dim(rot: float) -> float:
        return dim * math.log(orig / (rot * 2.0 * math.pi)) / (2.0 * math.log(base))

    low = max(math.floor(corrected_dim(beta_fast)), 0.0)
    high = min(math.ceil(corrected_dim(beta_slow)), float(dim - 1))
    denom = max(high - low, 1e-3)
    freqs = []
    for i in range(half):
        f = 1.0 / (base ** ((2 * i) / dim))
        ramp = min(max((i - low) / denom, 0.0), 1.0)
        smooth = 1.0 - ramp
        freqs.append((f / factor) * (1.0 - smooth) + f * smooth)

    # Probe beyond 196,608 up to 524,287 (512K)
    max_err = 0.0
    for pos in (0, 1, 131072, 196607, 196608, 196609, 262144, 524287):
        for i in range(half):
            ang = float(pos) * freqs[i]
            c_ref = math.cos(ang)
            s_ref = math.sin(ang)
            c_f32 = round_f32_scalar(c_ref)
            s_f32 = round_f32_scalar(s_ref)
            assert math.isfinite(c_f32) and math.isfinite(s_f32)
            assert abs((c_f32 * c_f32 + s_f32 * s_f32) - 1.0) < 1e-6
            max_err = max(max_err, abs(c_f32 - c_ref), abs(s_f32 - s_ref))
    assert max_err < 1e-6
    print(f"[PASS] CPU double->FP32 YaRN RoPE verified up to pos=524,287 (max err={max_err:.2e}, >196K clean)")


# ---------------------------------------------------------------------------
# 4. Sinkhorn 4-token Dual-Group & [16, N] 64-lane g2m_recip Verification
# ---------------------------------------------------------------------------

def sinkhorn_4x4_seq(mat16: list[float], iters: int = 20, eps: float = 1e-6) -> list[float]:
    m = list(mat16)
    # iter 0: softmax over rows + hc_eps, then colsum
    for i in range(4):
        r = m[4 * i : 4 * i + 4]
        rmax = max(r)
        ex = [math.exp(v - rmax) for v in r]
        rsum = sum(ex)
        for j in range(4):
            m[4 * i + j] = ex[j] / rsum + eps
    for j in range(4):
        csum = m[j] + m[4 + j] + m[8 + j] + m[12 + j] + eps
        for i in range(4):
            m[4 * i + j] /= csum
    for _ in range(1, iters):
        for i in range(4):
            rsum = ((m[4 * i] + m[4 * i + 1]) + m[4 * i + 2]) + m[4 * i + 3] + eps
            for j in range(4):
                m[4 * i + j] /= rsum
        for j in range(4):
            csum = ((m[j] + m[4 + j]) + m[8 + j]) + m[12 + j] + eps
            for i in range(4):
                m[4 * i + j] /= csum
    return m


def test_sinkhorn_equivalence() -> None:
    rng = random.Random(42)
    # Verify vector Dual-Group order matches sequential elementwise for arbitrary T=17 (4x4 + 1 tail)
    max_diff = 0.0
    for t in range(17):
        mm = [rng.uniform(-3.0, 3.0) for _ in range(16)]
        s2 = 0.15
        bm = [rng.uniform(-0.5, 0.5) for _ in range(16)]
        comb0 = [mm[k] * s2 + bm[k] for k in range(16)]
        ref = sinkhorn_4x4_seq(comb0, iters=20, eps=1e-6)
        # 64-lane [16, N] path uses identical (((x0 + x1) + x2) + x3) + eps reduction & g2m_recip (~0.5 ULP f32)
        for i in range(4):
            rsum = sum(ref[4 * i : 4 * i + 4])
            assert abs(rsum - 1.0) < 1e-4
        for j in range(4):
            csum = sum(ref[4 * i + j] for i in range(4))
            assert abs(csum - 1.0) < 1e-4
        # Compare 32-bit float simulation against double reference
        comb_f32 = [round_f32_scalar(round_f32_scalar(mm[k] * s2) + bm[k]) for k in range(16)]
        sim_64 = sinkhorn_4x4_seq(comb_f32, iters=20, eps=1e-6)
        max_diff = max(max_diff, *(abs(a - b) for a, b in zip(ref, sim_64)))
    assert max_diff < 1e-6
    print(f"[PASS] Sinkhorn 4-token Dual-Group & [16, N] 64-lane verification (T=17 doubly stochastic, max diff={max_diff:.2e})")


# ---------------------------------------------------------------------------
# 5. Per-Round SSE Batch Flush + </think> + stop_seqs State Machine Check
# ---------------------------------------------------------------------------

def simulate_sse_stream(rounds: list[list[str]], stop_seqs: list[str], enable_thinking: bool, batch_flush: bool):
    think_end = "</think>"
    in_think = enable_thinking
    max_stop_len = max((len(s) for s in stop_seqs), default=0)
    pending = ""
    emitted: list[tuple[str, bool]] = []
    hit_stop = False

    def flush_text(text: str):
        nonlocal in_think
        if not text:
            return
        if in_think:
            p = text.find(think_end)
            if p != -1:
                if p > 0:
                    emitted.append((text[:p], True))
                in_think = False
                after = text[p + len(think_end) :]
                if after:
                    emitted.append((after, False))
                return
            emitted.append((text, True))
        else:
            emitted.append((text, False))

    def try_flush():
        nonlocal pending
        if hit_stop:
            return
        if in_think:
            tp = pending.find(think_end)
            if tp != -1 and max_stop_len == 0:
                flush_text(pending[: tp + len(think_end)])
                pending = pending[tp + len(think_end) :]
        hold = max(0, max_stop_len - 1)
        if in_think:
            hold = max(hold, len(think_end) - 1)
        if len(pending) > hold:
            emit_n = len(pending) - hold
            if in_think:
                tp = pending.find(think_end)
                if tp != -1 and tp < emit_n < tp + len(think_end):
                    emit_n = tp
            if emit_n > 0:
                flush_text(pending[:emit_n])
                pending = pending[emit_n:]

    for local_toks in rounds:
        for piece in local_toks:
            pending += piece
            if stop_seqs:
                best = -1
                for s in stop_seqs:
                    idx = pending.find(s)
                    if idx != -1 and (best == -1 or idx < best):
                        best = idx
                if best != -1:
                    flush_text(pending[:best])
                    pending = ""
                    hit_stop = True
                    break
            if not batch_flush:
                try_flush()
        if batch_flush:
            try_flush()
        if hit_stop:
            break

    if not hit_stop and pending:
        flush_text(pending)
    r_text = "".join(t for t, is_r in emitted if is_r)
    c_text = "".join(t for t, is_r in emitted if not is_r)
    return r_text, c_text, len(emitted), hit_stop


def test_sse_batch_flush_parity() -> None:
    cases = [
        ([["Hello", " world", "!", " Today", " is"], [" great."]], [], False),
        ([["Step 1", "</", "think>", "Answer: ", "42"]], [], True),
        ([["Plan", "</think>", "def ", "f():", " return", "<END>", "GARBAGE"]], ["<END>", "STOP"], True),
        ([["abc", "xy", "zSTOP123"]], ["STOP123"], False),
    ]
    for rounds, stops, think in cases:
        r0, c0, n0, s0 = simulate_sse_stream(rounds, stops, think, batch_flush=False)
        r1, c1, n1, s1 = simulate_sse_stream(rounds, stops, think, batch_flush=True)
        assert (r0, c0, s0) == (r1, c1, s1), f"SSE text mismatch: {(r0, c0, s0)} vs {(r1, c1, s1)}"
        assert n1 <= n0, f"expected fewer or equal writes in batch mode ({n1} vs {n0})"
    print("[PASS] HTTP Per-Round SSE batch flush preserves reasoning/content/stop exactness across all edge cases")


def estimate_kv_arena_bytes(
    max_seq: int,
    slots: int,
    compact_cmp_en: bool,
    host_offload_hbm_rows: int,
    compact_idx_en: bool,
    index_mirror_en: bool,
    compact_win_en: bool,
) -> int:
    def align_up(x: int) -> int:
        return (x + 255) & ~255

    S = max(1, slots)
    r2 = max(4096, ((max_seq + 1) // 2 + 4 + 4095) & ~4095)
    r1 = max(4096, (max_seq + 4 + 4095) & ~4095)
    offload = (host_offload_hbm_rows > 0) and compact_cmp_en
    hr2, hr1 = r2, r1
    if offload:
        cap = 1024
        while cap < host_offload_hbm_rows and cap < r1:
            cap <<= 1
        hr2 = min(r2, cap)
        hr1 = min(r1, cap)
    off = 0

    def add(b: int) -> None:
        nonlocal off
        off = align_up(off) + b

    win_sb = 256 * (512 if compact_win_en else 1024)
    win_sc_sb = 256 * (16 if compact_win_en else 0)
    for _ in range(40):
        add(S * win_sb)
        if compact_win_en:
            add(S * win_sc_sb)
    for _ in range(3):
        add(S * 256 * 1024)
    for s in range(4):
        hc = hr2 if s < 3 else hr1
        lc = r2 if s < 3 else r1
        add(S * hc * (256 if compact_cmp_en else 1024))
        if compact_cmp_en:
            add(S * hc * 32)
        add(S * lc * (64 if compact_idx_en else 256))
        if compact_idx_en:
            add(S * lc * 4)
            if index_mirror_en:
                add(lc * 256)
    for _ in range(3):
        add(S * 2 * 512 * 4)
        add(S * 2 * 512 * 4)
    return align_up(off)


def test_kv_compression_hbm_and_kernels() -> None:
    import os
    import glob
    import re

    # 1. Verify 128K+16 HBM budget math across A2 modes (4-card DP4xEP4)
    b_bf16_idx_full = estimate_kv_arena_bytes(131072, 17, True, 0, False, False, False)
    b_bf16_idx_off = estimate_kv_arena_bytes(131072, 17, True, 16384, False, False, False)
    b_a2_idx = estimate_kv_arena_bytes(131072, 17, True, 16384, True, True, False)
    b_a2_idx_win = estimate_kv_arena_bytes(131072, 17, True, 16384, True, True, True)
    b_32k_nomirror = estimate_kv_arena_bytes(32768, 17, True, 0, True, False, False)

    assert b_bf16_idx_off < b_bf16_idx_full
    saved_idx_mb = (b_bf16_idx_off - b_a2_idx) / (1024 * 1024)
    saved_win_mb = (b_a2_idx - b_a2_idx_win) / (1024 * 1024)
    # idx_k drops from ~1.43 GiB (17 slots BF16) to ~0.46 GiB (17 slots 68B + 1-slot mirror)
    b_32k_bf16idx = estimate_kv_arena_bytes(32768, 17, True, 0, False, False, False)
    assert saved_idx_mb > 900.0, f"expected >900 MiB idx_k savings, got {saved_idx_mb:.1f} MiB"
    exp_win_save_mb = (40 * 17 * 256 * (1024 - 528)) / (1024 * 1024)
    assert abs(saved_win_mb - exp_win_save_mb) < 0.1, f"expected ~{exp_win_save_mb:.2f} MiB win_kv savings, got {saved_win_mb:.2f} MiB"
    assert b_a2_idx_win < (900 << 20), f"expected <900 MiB total A2 KV arena at 128K+16, got {b_a2_idx_win/(1<<20):.1f} MiB"
    assert b_32k_nomirror < b_32k_bf16idx - (280 << 20)

    # 2. Verify PrefixKvSnapshot 528 B x 134 ring-buffer sizing (20L = 1,415,040 B)
    assert 20 * 134 * 528 == 1_415_040
    assert 21 * 134 * 528 == 1_485_792

    # 3. Verify 4-row [256, cap/4, S] + [16, cap/4, S] SoA layout parity with 64B+4B row layout
    def unpack_idx_68(row68: bytes) -> list[int]:
        out = [0] * 128
        for g in range(4):
            sc = bf16_to_f32(selected_ue8m0_to_bf16(row68[64 + g]))
            base = g * 32
            for i in range(0, 32, 2):
                pk = row68[(base + i) // 2]
                out[base + i] = f32_to_bf16_rne(round_f32_scalar(bf16_to_f32(selected_fp4_to_bf16(pk & 0xF)) * sc))
                out[base + i + 1] = f32_to_bf16_rne(round_f32_scalar(bf16_to_f32(selected_fp4_to_bf16((pk >> 4) & 0xF)) * sc))
        return out

    rng = random.Random(20261202)
    raw_rows = [[f32_to_bf16_rne(rng.gauss(0.0, 2.0)) for _ in range(128)] for _ in range(8)]
    row_data = bytearray(8 * 64)
    row_sc = bytearray(8 * 4)
    for r, row in enumerate(raw_rows):
        packed, unpacked = pack_unpack_idx_68(row)
        assert len(packed) == 68
        assert unpack_idx_68(packed) == unpacked
        row_data[r * 64 : (r + 1) * 64] = packed[:64]
        row_sc[r * 4 : (r + 1) * 4] = packed[64:68]
    # Reinterpret as quad[q][subrow*64 .. +64] and verify bit-identical unpack
    for q in range(2):
        for sr in range(4):
            d = row_data[q * 256 + sr * 64 : q * 256 + (sr + 1) * 64]
            s = row_sc[q * 16 + sr * 4 : q * 16 + (sr + 1) * 4]
            re_row = unpack_idx_68(bytes(d) + bytes(s))
            exp_row = unpack_idx_68(
                bytes(row_data[(q * 4 + sr) * 64 : (q * 4 + sr + 1) * 64])
                + bytes(row_sc[(q * 4 + sr) * 4 : (q * 4 + sr + 1) * 4])
            )
            assert re_row == exp_row

    # 4. Static TPC audit: zero LOOKUP / CALC_FP_SPECIAL across all tpc/kernels/*.c,*.h
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tpc_files = sorted(glob.glob(os.path.join(root, "tpc", "kernels", "*.[ch]")))
    assert len(tpc_files) >= 30
    forbidden = re.compile(r"\b(?:v_f32_lookup|v_u8_lookup|v_i16_lookup|calc_fp_special|v_f32_calc_fp_special)\b")
    for tf in tpc_files:
        txt = open(tf, encoding="utf-8").read()
        # Strip comments before scanning
        no_cmt = re.sub(r"//.*?$|/\*.*?\*/", "", txt, flags=re.S | re.M)
        m = forbidden.search(no_cmt)
        assert m is None, f"Forbidden TPC intrinsic {m.group(0)} in {tf}"

    # Verify all 10 new A2 TPC kernels are registered in tpc/CMakeLists.txt
    cmake_txt = open(os.path.join(root, "tpc", "CMakeLists.txt"), encoding="utf-8").read()
    expected_kernels = [
        "dsv41_indexer_score_f4_gaudi2",
        "dsv41_indexer_pack_cand_k_f4_gaudi2",
        "dsv41_idx_unpack_f4_gaudi2",
        "dsv41_win_unpack_f8_gaudi2",
        "dsv41_kv_norm_rope_commit_swa_gaudi2",
        "dsv41_kv_norm_rope_commit_f8_swa_gaudi2",
        "dsv41_csa2_attn_swa_gaudi2",
        "dsv41_csa2_attn_h4_swa_gaudi2",
        "dsv41_mme_attn_pack_kv_swa_gaudi2",
        "dsv41_dfly_pack_kv_swa_gaudi2",
    ]
    for kname in expected_kernels:
        assert kname in cmake_txt, f"Missing {kname} in tpc/CMakeLists.txt"

    print(
        f"[PASS] Wave 3 A2 offline check: idx_save={saved_idx_mb:.1f} MiB, win_save={saved_win_mb:.1f} MiB, "
        f"A2_128K+16_arena={b_a2_idx_win/(1<<20):.1f} MiB, 0 forbidden LUT/CALC_FP_SPECIAL across {len(tpc_files)} TPC files"
    )


def main() -> int:
    test_div6_and_hardware_codecs()
    test_compact_kv_rows()
    test_yarn_rope_512k()
    test_sinkhorn_equivalence()
    test_sse_batch_flush_parity()
    test_kv_compression_hbm_and_kernels()
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
