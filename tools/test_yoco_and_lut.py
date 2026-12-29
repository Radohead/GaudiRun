#!/usr/bin/env python3
"""Offline verification suite for A5:
1. DeepInfer Ascend 8-entry register-only reciprocal LUT (0 ULP across all 126 positive e4m3fn scales).
2. Exhaustive FP4 E2M1 midpoint flip audit across 126 positive e4m3fn scales x 32,640 finite non-negative BF16 values.
3. Table-free check across modified TPC kernels (0 v_f32_lookup / calc_fp_special).
4. YOCO Bounded Replay tail decoupling (256 -> 144/140, plus 256/0 fallback) boundary & KV/DSpark/prefix invariants.
"""

from __future__ import annotations

from fractions import Fraction
import pathlib
import re
import struct
import sys


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def f32_to_bits(x: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0x7F800000 if x > 0 else 0xFF800000


def bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def rne_f32(x: float) -> float:
    return bits_to_f32(f32_to_bits(x))


def e4m3fn_decode_pos(code: int) -> float:
    exp = (code >> 3) & 0xF
    man = code & 0x7
    if exp == 0:
        return man * (1.0 / 512.0)
    return bits_to_f32(((exp + 120) << 23) | (man << 20))


# ---------------------------------------------------------------------------
# 1 & 2. 8-entry reciprocal LUT + FP4 midpoint flip audit
# ---------------------------------------------------------------------------

MIDS_FRAC = [
    Fraction(1, 4),
    Fraction(3, 4),
    Fraction(5, 4),
    Fraction(7, 4),
    Fraction(5, 2),
    Fraction(7, 2),
    Fraction(5, 1),
]


def q_exact_frac(ax: float, sc: float) -> int:
    q = Fraction(ax) / Fraction(sc)
    if q > MIDS_FRAC[6]:
        return 7
    if q >= MIDS_FRAC[5]:
        return 6
    if q > MIDS_FRAC[4]:
        return 5
    if q >= MIDS_FRAC[3]:
        return 4
    if q > MIDS_FRAC[2]:
        return 3
    if q >= MIDS_FRAC[1]:
        return 2
    if q > MIDS_FRAC[0]:
        return 1
    return 0


def q_e2m1_code_scaled(ax: float, sc: float) -> int:
    c = 0
    if ax > rne_f32(sc * 0.25):
        c = 1
    if ax >= rne_f32(sc * 0.75):
        c = 2
    if ax > rne_f32(sc * 1.25):
        c = 3
    if ax >= rne_f32(sc * 1.75):
        c = 4
    if ax > rne_f32(sc * 2.5):
        c = 5
    if ax >= rne_f32(sc * 3.5):
        c = 6
    if ax > rne_f32(sc * 5.0):
        c = 7
    return c


def q_mul_inv_cmp(ax: float, inv_sc: float) -> int:
    y = rne_f32(ax * inv_sc)
    c = 0
    if y > 0.25:
        c = 1
    if y >= 0.75:
        c = 2
    if y > 1.25:
        c = 3
    if y >= 1.75:
        c = 4
    if y > 2.5:
        c = 5
    if y >= 3.5:
        c = 6
    if y > 5.0:
        c = 7
    return c


def bf16_to_fp4_rne(mag_bf16: int) -> int:
    f = bits_to_f32(mag_bf16 << 16)
    c = 0
    if f > 0.25:
        c = 1
    if f >= 0.75:
        c = 2
    if f > 1.25:
        c = 3
    if f >= 1.75:
        c = 4
    if f > 2.5:
        c = 5
    if f >= 3.5:
        c = 6
    if f > 5.0:
        c = 7
    return c


def q_ascend_sticky(ax: float, inv_sc: float) -> int:
    y = rne_f32(ax * inv_sc)
    yb = f32_to_bits(y)
    high = (yb >> 16) & 0x7FFF
    low = yb & 0xFFFF
    mag = min(high, 0x40C0)
    sticky = mag | (1 if low != 0 else 0)
    return bf16_to_fp4_rne(sticky)


def verify_reciprocal_lut_and_fp4() -> None:
    recip_table = [f32_to_bits(8.0 / (8 + m)) for m in range(8)]
    ulp_errors = 0
    for code in range(1, 127):
        sf = e4m3fn_decode_pos(code)
        sf_bits = f32_to_bits(sf)
        mant = (sf_bits >> 20) & 7
        exp = (sf_bits >> 23) & 0xFF
        inv_bits = recip_table[mant] + ((127 - exp) << 23)
        exact_inv_bits = f32_to_bits(1.0 / sf)
        if inv_bits != exact_inv_bits:
            ulp_errors += 1
    assert ulp_errors == 0, f"8-entry LUT ULP errors: {ulp_errors}"

    bf16_vals = [bits_to_f32(h << 16) for h in range(0x7F80)]
    total_pairs = 0
    flips_scaled = 0
    flips_mul = 0
    flips_sticky = 0
    reach_pairs = 0
    reach_flips_scaled = 0
    reach_flips_mul = 0
    reach_flips_sticky = 0

    for code in range(1, 127):
        sc = e4m3fn_decode_pos(code)
        inv_sc = bits_to_f32(recip_table[(f32_to_bits(sc) >> 20) & 7] + ((127 - ((f32_to_bits(sc) >> 23) & 0xFF)) << 23))
        sc6 = sc * 6.5
        for ax in bf16_vals:
            total_pairs += 1
            ref = q_exact_frac(ax, sc)
            c_sc = q_e2m1_code_scaled(ax, sc)
            c_mi = q_mul_inv_cmp(ax, inv_sc)
            c_st = q_ascend_sticky(ax, inv_sc)
            if c_sc != ref:
                flips_scaled += 1
            if c_mi != ref:
                flips_mul += 1
            if c_st != ref:
                flips_sticky += 1
            if ax <= sc6:
                reach_pairs += 1
                if c_sc != ref:
                    reach_flips_scaled += 1
                if c_mi != ref:
                    reach_flips_mul += 1
                if c_st != ref:
                    reach_flips_sticky += 1

    assert flips_scaled == 0 and reach_flips_scaled == 0
    assert flips_mul == 42 and reach_flips_mul == 42
    assert flips_sticky == 42 and reach_flips_sticky == 42
    print(
        f"[PASS] 8-entry LUT: {ulp_errors}/126 ULP errors | "
        f"FP4 audit ({total_pairs} pairs, {reach_pairs} reachable): "
        f"q_e2m1_code_scaled={flips_scaled} flips, "
        f"x*inv_sc={flips_mul} flips, Ascend sticky={flips_sticky} flips"
    )


def verify_tpc_table_free() -> None:
    kernels = [
        "tpc/kernels/dsv41_csa2_attn_gaudi2.c",
        "tpc/kernels/dsv41_csa2_attn_f4_gaudi2.c",
        "tpc/kernels/dsv41_csa2_attn_h4_gaudi2.c",
        "tpc/kernels/dsv41_csa2_attn_h4_f4_gaudi2.c",
        "tpc/kernels/dsv41_kv_commit_gaudi2.c",
        "tpc/kernels/dsv41_kv_commit_f4_gaudi2.c",
    ]
    pat = re.compile(r"\b(v_f32_lookup|lookup|calc_fp_special)\b", re.IGNORECASE)
    for rel in kernels:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        no_comments = re.sub(r"//.*", "", re.sub(r"/\*.*?\*/", "", src, flags=re.S))
        hits = pat.findall(no_comments)
        assert not hits, f"Forbidden table instruction in {rel}: {hits}"
    print(f"[PASS] Table-free check across {len(kernels)} TPC kernels (0 lookup / calc_fp_special)")


# ---------------------------------------------------------------------------
# 3. YOCO Bounded Replay Tail Decoupling Model Check
# ---------------------------------------------------------------------------

K_WIN_SIZE = 128
K_WIN_CAP = 256


def simulate_prefill_slot_range(
    total: int,
    start_off: int,
    end_off: int,
    replay_min_pos: int,
    raw_replay_tail: int,
    world_size: int = 4,
    pf_macro_T: int = 1024,
    rank: int = 0,
) -> tuple[list[dict], int]:
    """Exact mirror of Dsv41Engine::prefill_slot_range chunk planner."""
    chunk_sz = K_WIN_SIZE
    if start_off == 0 and end_off == total and total <= chunk_sz:
        return (
            [
                {
                    "kind": "dyn",
                    "off": 0,
                    "n": total,
                    "max_layers": 40,
                    "rmin": 0,
                    "seed_dspark": True,
                    "compute_logits": True,
                    "sp4": False,
                }
            ],
            0,
        )

    replay_tail = max(K_WIN_SIZE, (raw_replay_tail + 1) & ~1) if raw_replay_tail > 0 else 0
    tail_start = (
        ((total - replay_tail) & ~1)
        if (replay_tail > 0 and total > replay_tail)
        else (0 if replay_tail > 0 else total)
    )
    sp4_ok = world_size in (4, 8) and replay_tail >= K_WIN_SIZE
    sp4_1024_ok = sp4_ok and pf_macro_T >= 1024
    sp4_512_ok = sp4_ok and pf_macro_T == 512
    sp4_128_ok = sp4_ok
    sp4_macro_1024 = world_size * 1024
    sp4_macro_512 = world_size * 512
    sp4_macro = world_size * K_WIN_CAP
    sp4_macro_128 = world_size * K_WIN_SIZE

    def next_lookahead(next_off: int) -> tuple[int, int]:
        if sp4_1024_ok and (next_off % K_WIN_CAP) == 0 and next_off + sp4_macro_1024 <= end_off and next_off + sp4_macro_1024 <= tail_start:
            return (next_off + rank * 1024, 1024)
        if sp4_512_ok and (next_off % K_WIN_CAP) == 0 and next_off + sp4_macro_512 <= end_off and next_off + sp4_macro_512 <= tail_start:
            return (next_off + rank * 512, 512)
        if sp4_ok and (next_off % K_WIN_CAP) == 0 and next_off + sp4_macro <= end_off and next_off + sp4_macro <= tail_start:
            return (next_off + rank * K_WIN_CAP, K_WIN_CAP)
        if sp4_128_ok and (next_off % K_WIN_CAP) == 0 and next_off + sp4_macro_128 <= end_off and next_off + sp4_macro_128 <= tail_start:
            return (next_off + rank * K_WIN_SIZE, K_WIN_SIZE)
        next_rem = end_off - next_off
        next_budget = (
            min(next_rem, tail_start - next_off)
            if (next_off < tail_start and (tail_start - next_off) >= K_WIN_SIZE)
            else next_rem
        )
        if next_budget >= K_WIN_CAP:
            return (next_off, K_WIN_CAP)
        if next_budget >= K_WIN_SIZE:
            return (next_off, K_WIN_SIZE)
        return (-1, 0)

    chunks: list[dict] = []
    off = start_off
    la_pos, la_len = -1, 0
    while off < end_off:
        if la_pos >= 0:
            # Verify lookahead predicted exact chunk start and length!
            pass
        if sp4_1024_ok and (off % K_WIN_CAP) == 0 and off + sp4_macro_1024 <= end_off and off + sp4_macro_1024 <= tail_start:
            my_pos = off + rank * 1024
            if la_pos >= 0:
                assert (la_pos, la_len) == (my_pos, 1024)
            replay_min_pos = off + sp4_macro_1024
            la_pos, la_len = next_lookahead(off + sp4_macro_1024)
            chunks.append({"kind": "sp4_1024", "off": off, "n": sp4_macro_1024, "max_layers": 21, "rmin": 0, "seed_dspark": False, "compute_logits": False, "sp4": True})
            off += sp4_macro_1024
            continue
        if sp4_512_ok and (off % K_WIN_CAP) == 0 and off + sp4_macro_512 <= end_off and off + sp4_macro_512 <= tail_start:
            my_pos = off + rank * 512
            if la_pos >= 0:
                assert (la_pos, la_len) == (my_pos, 512)
            replay_min_pos = off + sp4_macro_512
            la_pos, la_len = next_lookahead(off + sp4_macro_512)
            chunks.append({"kind": "sp4_512", "off": off, "n": sp4_macro_512, "max_layers": 21, "rmin": 0, "seed_dspark": False, "compute_logits": False, "sp4": True})
            off += sp4_macro_512
            continue
        if sp4_ok and (off % K_WIN_CAP) == 0 and off + sp4_macro <= end_off and off + sp4_macro <= tail_start:
            my_pos = off + rank * K_WIN_CAP
            if la_pos >= 0:
                assert (la_pos, la_len) == (my_pos, K_WIN_CAP)
            replay_min_pos = off + sp4_macro
            la_pos, la_len = next_lookahead(off + sp4_macro)
            chunks.append({"kind": "sp4_256", "off": off, "n": sp4_macro, "max_layers": 21, "rmin": 0, "seed_dspark": False, "compute_logits": False, "sp4": True})
            off += sp4_macro
            continue
        if sp4_128_ok and (off % K_WIN_CAP) == 0 and off + sp4_macro_128 <= end_off and off + sp4_macro_128 <= tail_start:
            my_pos = off + rank * K_WIN_SIZE
            if la_pos >= 0:
                assert (la_pos, la_len) == (my_pos, K_WIN_SIZE)
            replay_min_pos = off + sp4_macro_128
            la_pos, la_len = next_lookahead(off + sp4_macro_128)
            chunks.append({"kind": "sp4_128", "off": off, "n": sp4_macro_128, "max_layers": 21, "rmin": 0, "seed_dspark": False, "compute_logits": False, "sp4": True})
            off += sp4_macro_128
            continue

        rem_slice = end_off - off
        rem_budget = (
            min(rem_slice, tail_start - off)
            if (off < tail_start and (tail_start - off) >= K_WIN_SIZE)
            else rem_slice
        )
        if rem_budget >= K_WIN_CAP:
            n = K_WIN_CAP
        elif rem_budget >= K_WIN_SIZE:
            n = K_WIN_SIZE
        else:
            n = min(chunk_sz, rem_budget)

        if la_pos >= 0:
            assert (la_pos, la_len) == (off, n), f"lookahead mismatch: {(la_pos, la_len)} vs {(off, n)}"

        is_last = (off + n == total)
        need_dspark = (off + n > total - K_WIN_SIZE)
        skip_decoder = (replay_tail > 0) and (off + n <= tail_start) and (not is_last) and (not need_dspark)
        if skip_decoder:
            replay_min_pos = off + n
        max_layers = 21 if skip_decoder else 40
        rmin = 0 if skip_decoder else replay_min_pos

        if n in (K_WIN_CAP, K_WIN_SIZE):
            la_pos, la_len = next_lookahead(off + n)
        else:
            la_pos, la_len = -1, 0

        chunks.append(
            {
                "kind": f"pf{n}" if n in (K_WIN_CAP, K_WIN_SIZE) else "dyn",
                "off": off,
                "n": n,
                "max_layers": max_layers,
                "rmin": rmin,
                "seed_dspark": need_dspark,
                "compute_logits": is_last,
                "sp4": False,
            }
        )
        off += n

    return chunks, replay_min_pos


def build_server_save_points(total: int, start_off: int, raw_replay_tail: int) -> list[tuple[int, bool]]:
    if total < 512:
        return []
    replay_tail = max(K_WIN_SIZE, (raw_replay_tail + 1) & ~1) if raw_replay_tail > 0 else 0
    min_tail = replay_tail if replay_tail > 0 else 256
    tail_start = ((total - replay_tail) & ~1) if (replay_tail > 0 and total > replay_tail) else 0
    replay_boundary = ((tail_start // 256) * 256) if (tail_start > 0 and total > 512) else 0
    pts: list[tuple[int, bool]] = []
    for p in [2048, 4096, 6144, 8192, 12288, 16384] + list(range(24576, replay_boundary + 1, 8192)):
        if p > start_off and p >= 2048 and p <= replay_boundary and (total - p) >= min_tail:
            if (p, False) not in pts:
                pts.append((p, False))
    if replay_boundary >= 512 and (replay_boundary, False) not in pts:
        if replay_boundary > start_off and (total - replay_boundary) >= min_tail:
            pts.append((replay_boundary, False))
    if (total & 1) == 1 and total >= 512:
        p_save = total - 1
        if p_save >= 256 and p_save > start_off and (p_save - tail_start) >= 128:
            pts.append((p_save, True))
    pts.sort(key=lambda x: (x[0], x[1]))
    return pts


def verify_yoco_boundary_logic() -> None:
    lengths = [130, 256, 300, 512, 513, 1000, 1024, 2192, 4096, 4097, 4112, 4240, 8192, 16384, 16528]
    checked = 0
    for raw_rt in (128, 144, 140, 256, 0):
        for ws in (4, 8):
            for pf_t in (256, 512, 1024):
                for total in lengths:
                    chunks, rmin_end = simulate_prefill_slot_range(total, 0, total, 0, raw_rt, ws, pf_t)
                    checked += 1
                    # Under fast_pf128, NEVER emit a <128 run_forward_dynamic chunk at 21L!
                    for c in chunks:
                        if c["max_layers"] == 21:
                            assert c["kind"] != "dyn" and c["n"] >= K_WIN_SIZE, (
                                f"Unexpected <128 dyn 21L chunk: total={total} rt={raw_rt} chunk={c}"
                            )
                    # Verify full coverage [0 .. total) with no gaps or overlaps
                    cur = 0
                    win_l0_20: set[int] = set()
                    win_l21_39: set[int] = set()
                    mtp_win: set[int] = set()
                    toks_40l = 0
                    for c in chunks:
                        assert c["off"] == cur
                        assert (c["off"] & 1) == 0, f"odd chunk start {c}"
                        assert c["n"] > 0
                        if c["kind"] == "dyn":
                            assert c["n"] <= K_WIN_SIZE, f"dyn chunk > 128 breaks use_linear_win: {c}"
                        pos_range = range(c["off"], c["off"] + c["n"])
                        # L0..L20 win_kv updates (sp4 syncs last 256; normal chunks write [off..off+n-1])
                        if c["sp4"]:
                            for p in range(max(0, c["off"] + c["n"] - K_WIN_CAP), c["off"] + c["n"]):
                                win_l0_20.add(p)
                        else:
                            for p in pos_range:
                                win_l0_20.add(p)
                        if c["max_layers"] == 40:
                            toks_40l += c["n"]
                            for p in pos_range:
                                # Every L21..L39 attention step reads [max(rmin, p - 127) .. p]
                                w_lo = max(c["rmin"], max(0, p - (K_WIN_SIZE - 1)))
                                for k in range(w_lo, p):
                                    assert k in win_l21_39, f"missing win_kv[21..39] pos={k} at q={p} total={total} rt={raw_rt}"
                                win_l21_39.add(p)
                        if c["seed_dspark"]:
                            tail_n = min(c["n"], K_WIN_CAP)
                            for p in range(c["off"] + c["n"] - tail_n, c["off"] + c["n"]):
                                mtp_win.add(p)
                        cur += c["n"]
                    assert cur == total
                    assert chunks[-1]["compute_logits"] is True
                    # Last 128 tokens must be present in L0..L20 win_kv, L21..L39 win_kv, and mtp_win_kv
                    last128 = range(max(0, total - K_WIN_SIZE), total)
                    for p in last128:
                        assert p in win_l0_20
                        assert p in win_l21_39
                        assert p in mtp_win
                    # If replay enabled and total > replay_tail, 40L covers >= expected_tail and < expected_tail + 128!
                    if raw_rt > 0 and total > raw_rt:
                        rt_eff = max(K_WIN_SIZE, (raw_rt + 1) & ~1)
                        expected_tail = total - ((total - rt_eff) & ~1)
                        assert expected_tail <= toks_40l < expected_tail + K_WIN_SIZE, (
                            f"total={total} rt={raw_rt}: toks_40l={toks_40l} vs expected [{expected_tail}, {expected_tail + K_WIN_SIZE})"
                        )
                        assert rmin_end == total - toks_40l

                    # Also verify save-point + prefix-hit resumption invariants
                    sps = build_server_save_points(total, 0, raw_rt)
                    off_s = 0
                    rmin_s = 0
                    for sp_len, full40 in sps:
                        sub_chunks, rmin_s = simulate_prefill_slot_range(total, off_s, sp_len, rmin_s, raw_rt, ws, pf_t)
                        if not full40:
                            assert sp_len % 256 == 0
                            assert all(sc["max_layers"] == 21 for sc in sub_chunks)
                        else:
                            assert (sp_len - rmin_s) >= 128
                        off_s = sp_len
                    if off_s < total:
                        sub_chunks, rmin_s = simulate_prefill_slot_range(total, off_s, total, rmin_s, raw_rt, ws, pf_t)
                        assert (total - rmin_s) >= 128

    # Explicitly verify ZERO <128 21L dyn chunks for total in {4096, 16384} & replay_tail in {128, 144, 256}
    for tot in (4096, 16384):
        for rt in (128, 144, 256):
            chs, rmn = simulate_prefill_slot_range(tot, 0, tot, 0, rt, world_size=4, pf_macro_T=1024)
            assert all(c["kind"] != "dyn" for c in chs), f"Expected zero dyn chunks for tot={tot}, rt={rt}: {chs}"
            assert rmn == (tot - rt if rt in (128, 256) else tot - 256)
            assert sum(c["n"] for c in chs if c["max_layers"] == 40) == (rt if rt in (128, 256) else 256)
            if rt == 128:
                assert chs[-2]["kind"] == "pf128" and chs[-2]["max_layers"] == 21
                assert chs[-1]["kind"] == "pf128" and chs[-1]["max_layers"] == 40

    # Verify 4096 + 144 = 4240 and 16384 + 144 = 16528 run exact 144-token 40L tail with zero <128 21L chunks
    for base_sp4 in (4096, 16384):
        chs, rmn = simulate_prefill_slot_range(base_sp4 + 144, 0, base_sp4 + 144, 0, 144, world_size=4, pf_macro_T=1024)
        assert rmn == base_sp4
        assert sum(c["n"] for c in chs if c["max_layers"] == 40) == 144
        assert [c["kind"] for c in chs[-2:]] == ["pf128", "dyn"]
        assert all(c["max_layers"] == 21 and c["kind"] != "dyn" for c in chs[:-2])

    print(f"[PASS] YOCO bounded replay boundary & prefix invariants verified across {checked} configurations (0 <128 dyn 21L chunks)")


def main() -> int:
    verify_reciprocal_lut_and_fp4()
    verify_tpc_table_free()
    verify_yoco_boundary_logic()
    print("ALL A5 OFFLINE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
