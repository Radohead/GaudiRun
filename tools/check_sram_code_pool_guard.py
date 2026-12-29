#!/usr/bin/env python3
"""Static CI guard for unified Decode+Prefill kHot[] SRAM TPC code pool (G2-BUG-49 / Pitfall #41).

Enforces:
  1. `src/dsv41_engine.cpp` defines non-empty, duplicate-free `kHot[]` wired through
     `sram_pool_on && is_decode_hot_kernel(name)`.
  2. Critical Prefill (incl. pf0/1/2, flat MoE, SP8 FP8 attention) and Decode hot kernels
     cannot be accidentally dropped from `kHot[]` (prevents 32-bit HI-window I-Cache flushes).
  3. `tools/scal-g2m-sram-code.json` keeps `"tpc_barrier_in_sram": true`.
  4. When `--obj-dir` is given (or auto-detected at `build/tpc`), every `kHot[]` kernel ELF32/ELF64
     `.text` rounded up to 256 B alignment sums to <= 2,619,392 B (2.5 MiB - 2,048 B barrier reserve).
     Missing or corrupt `.o` files fail closed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
import sys
import tempfile

ALIGN_BYTES = 256
SRAM_POOL_TOTAL_BYTES = 2560 * 1024  # 2.5 MiB
TPC_BARRIER_RESERVE_BYTES = 2048     # tpc_barrier_in_sram: true
SRAM_POOL_BUDGET_BYTES = SRAM_POOL_TOTAL_BYTES - TPC_BARRIER_RESERVE_BYTES  # 2,619,392 B

REQUIRED_PREFILL_HOT: tuple[str, ...] = (
    "dsv41_indexer_topk_pf0_gaudi2",
    "dsv41_indexer_topk_pf1_gaudi2",
    "dsv41_indexer_topk_pf2_gaudi2",
    "dsv41_moe_gather_flat_f8_gaudi2",
    "dsv41_moe_swiglu_flat_f8_gaudi2",
    "dsv41_moe_reduce_flat_f8_gaudi2",
    "dsv41_mme_attn_pack_kv_f8_gaudi2",
    "dsv41_mme_attn_softmax_split_f8_gaudi2",
    "dsv41_mme_attn_softmax_split_qsc_gaudi2",
    "dsv41_idx_unpack_f4_f8_gaudi2",
    "dsv41_idx_unpack_f4_gaudi2",
    "dsv41_iq_to_f8_gaudi2",
    "dsv41_o_invrope_add_f8_gaudi2",
    "dsv41_rmsnorm_rescale_f8_gaudi2",
    "dsv41_kv_norm_rope_commit_f8_gaudi2",
    "dsv41_hc_pre_norm_s64_gaudi2",
    "dsv41_sinkhorn_64lane_gaudi2",
)

REQUIRED_DECODE_HOT: tuple[str, ...] = (
    "dsv41_hc_post_gaudi2",
    "dsv41_bf16_to_f8_dyn_gaudi2",
    "dsv41_final_norm_f8_gaudi2",
    "dsv41_lmhead_topk_cand_gaudi2",
    "dsv41_lmhead_rescore_gaudi2",
    "dsv41_argmax_gaudi2",
    "dsv41_moe_sram_swiglu_f8_gaudi2",
    "dsv41_c1_zb_gather_qman_gaudi2",
    "dsv41_mega_mhc_f8_gaudi2",
    "dsv41_mega_mhc_s24_gaudi2",
)


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def elf_text_size(path: pathlib.Path) -> int | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < 16 or data[:4] != b"\x7fELF" or data[5] != 1:
        return None
    if data[4] == 1:
        if len(data) < 52:
            return None
        e_shoff = struct.unpack_from("<I", data, 32)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 46)
        w, min_sz, off_pos, sz_pos = "<I", 40, 16, 20
    elif data[4] == 2:
        if len(data) < 64:
            return None
        e_shoff = struct.unpack_from("<Q", data, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
        w, min_sz, off_pos, sz_pos = "<Q", 64, 24, 32
    else:
        return None
    if e_shentsize < min_sz or e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        return None
    if e_shoff + e_shnum * e_shentsize > len(data):
        return None
    shstr_off = e_shoff + e_shstrndx * e_shentsize
    shstr_data_off = struct.unpack_from(w, data, shstr_off + off_pos)[0]
    shstr_size = struct.unpack_from(w, data, shstr_off + sz_pos)[0]
    if shstr_data_off > len(data) or shstr_size > len(data) - shstr_data_off:
        return None
    strtab = data[shstr_data_off : shstr_data_off + shstr_size]
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", data, off)[0]
        if sh_name >= len(strtab):
            continue
        end = strtab.find(b"\x00", sh_name)
        name = strtab[sh_name:end].decode("ascii", errors="ignore") if end >= 0 else ""
        if name == ".text":
            return int(struct.unpack_from(w, data, off + sz_pos)[0])
    return None


def parse_khot(engine_cpp: pathlib.Path) -> tuple[list[str], str]:
    txt = engine_cpp.read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r"static\s+constexpr\s+std::string_view\s+kHot\[\]\s*=\s*\{(.*?)\};",
        txt,
        re.DOTALL,
    )
    if not m:
        return [], txt
    body = re.sub(r"//.*", "", m.group(1))
    names = re.findall(r'"([^"]+)"', body)
    return names, txt


def _find_tpc_barrier_in_sram(obj: object) -> list[bool]:
    found: list[bool] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "tpc_barrier_in_sram" and isinstance(v, bool):
                found.append(v)
            else:
                found.extend(_find_tpc_barrier_in_sram(v))
    elif isinstance(obj, list):
        for it in obj:
            found.extend(_find_tpc_barrier_in_sram(it))
    return found


def audit(root: pathlib.Path, obj_dir: pathlib.Path | None) -> tuple[list[str], dict[str, int]]:
    errors: list[str] = []
    stats: dict[str, int] = {"count": 0, "raw_bytes": 0, "aligned_bytes": 0, "budget_bytes": SRAM_POOL_BUDGET_BYTES}

    eng_cpp = root / "src" / "dsv41_engine.cpp"
    if not eng_cpp.is_file():
        return [f"missing {eng_cpp}"], stats

    names, txt = parse_khot(eng_cpp)
    if not names:
        return ["kHot[] definition missing or empty in src/dsv41_engine.cpp"], stats
    stats["count"] = len(names)

    if "sram_pool_on && is_decode_hot_kernel(name)" not in txt:
        errors.append("src/dsv41_engine.cpp missing `sram_pool_on && is_decode_hot_kernel(name)` wiring")

    seen: set[str] = set()
    dups: list[str] = []
    for nm in names:
        if nm in seen:
            dups.append(nm)
        seen.add(nm)
    if dups:
        errors.append(f"duplicate entries in kHot[]: {sorted(set(dups))}")

    missing_pf = [k for k in REQUIRED_PREFILL_HOT if k not in seen]
    if missing_pf:
        errors.append(f"critical Prefill hot kernel(s) dropped from kHot[] (Pitfall #41 / G2-BUG-49): {missing_pf}")

    missing_dec = [k for k in REQUIRED_DECODE_HOT if k not in seen]
    if missing_dec:
        errors.append(f"critical Decode hot kernel(s) dropped from kHot[]: {missing_dec}")

    scal_cfg = root / "tools" / "scal-g2m-sram-code.json"
    if not scal_cfg.is_file():
        errors.append("missing tools/scal-g2m-sram-code.json")
    else:
        try:
            cfg = json.loads(scal_cfg.read_text(encoding="utf-8"))
            flags = _find_tpc_barrier_in_sram(cfg)
            if not flags or not all(flags):
                errors.append(f"tools/scal-g2m-sram-code.json must set tpc_barrier_in_sram=true (found {flags})")
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON in tools/scal-g2m-sram-code.json: {exc}")

    if obj_dir is not None:
        if not obj_dir.is_dir():
            errors.append(f"obj-dir does not exist: {obj_dir}")
        else:
            raw_sum = 0
            aligned_sum = 0
            for nm in sorted(seen):
                op = obj_dir / f"{nm}.o"
                if not op.is_file():
                    errors.append(f"missing ELF object for kHot[] entry: {nm}.o")
                    continue
                sz = elf_text_size(op)
                if sz is None or sz <= 0:
                    errors.append(f"unparsable/empty .text in ELF object: {nm}.o")
                    continue
                raw_sum += sz
                aligned_sum += align_up(sz, ALIGN_BYTES)
            stats["raw_bytes"] = raw_sum
            stats["aligned_bytes"] = aligned_sum
            if aligned_sum > SRAM_POOL_BUDGET_BYTES:
                over = aligned_sum - SRAM_POOL_BUDGET_BYTES
                errors.append(
                    f"kHot[] SRAM code pool overflow: aligned={aligned_sum} B > budget={SRAM_POOL_BUDGET_BYTES} B "
                    f"(2.5 MiB - {TPC_BARRIER_RESERVE_BYTES} B reserve, +{over} B over)"
                )

    return errors, stats


def _write_elf32(path: pathlib.Path, text_size: int) -> None:
    shstrtab = b"\x00.text\x00.shstrtab\x00"
    ehsize, shentsize, shnum, shstrndx = 52, 40, 3, 2
    text_off = 64
    strtab_off = text_off + text_size
    shoff = (strtab_off + len(shstrtab) + 3) & ~3
    data = bytearray(shoff + shnum * shentsize)
    ident = b"\x7fELF" + bytes([1, 1, 1, 0]) + bytes(8)
    struct.pack_into(
        "<16sHHIIIIIHHHHHH", data, 0, ident, 1, 0, 1, 0, 0, shoff, 0,
        ehsize, 0, 0, shentsize, shnum, shstrndx,
    )
    data[strtab_off : strtab_off + len(shstrtab)] = shstrtab
    struct.pack_into("<IIIIIIIIII", data, shoff + shentsize, 1, 1, 6, 0, text_off, text_size, 0, 0, 16, 0)
    struct.pack_into("<IIIIIIIIII", data, shoff + 2 * shentsize, 7, 3, 0, 0, strtab_off, len(shstrtab), 0, 0, 1, 0)
    path.write_bytes(bytes(data))


def _make_fixture(root: pathlib.Path, names: list[str], barrier: bool = True,
                  text_sizes: dict[str, int] | None = None, wire_ok: bool = True) -> pathlib.Path:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "tools").mkdir(parents=True, exist_ok=True)
    obj_dir = root / "build" / "tpc"
    obj_dir.mkdir(parents=True, exist_ok=True)
    entries = ",\n".join(f'            "{n}"' for n in names)
    wiring = "sram_pool_on && is_decode_hot_kernel(name)" if wire_ok else "sram_pool_on"
    (root / "src" / "dsv41_engine.cpp").write_text(
        f"void load() {{\n"
        f"    static constexpr std::string_view kHot[] = {{\n{entries}\n    }};\n"
        f"    return rt_.load_tpc_elf(p, {wiring});\n"
        f"}}\n",
        encoding="utf-8",
    )
    (root / "tools" / "scal-g2m-sram-code.json").write_text(
        json.dumps({"gaudi2": {"tpc_barrier_in_sram": barrier}}),
        encoding="utf-8",
    )
    for n in set(names):
        sz = (text_sizes or {}).get(n, 4096)
        if sz >= 0:
            _write_elf32(obj_dir / f"{n}.o", sz)
    return obj_dir


def run_self_test() -> int:
    base_names = list(REQUIRED_PREFILL_HOT) + list(REQUIRED_DECODE_HOT)
    failures = 0

    def expect_red(label: str, names: list[str], substr: str, barrier: bool = True,
                   text_sizes: dict[str, int] | None = None, wire_ok: bool = True) -> None:
        nonlocal failures
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            obj_dir = _make_fixture(root, names, barrier=barrier, text_sizes=text_sizes, wire_ok=wire_ok)
            errs, _ = audit(root, obj_dir)
            ok = any(substr in e for e in errs)
            print(f"[self-test] {label:28s}: {'PASS (RED caught)' if ok else 'FAIL (MISSED)'} | {errs}")
            if not ok:
                failures += 1

    # 1. Exact overflow by +256 B above 2.5 MiB - 2048 B
    per_k = 4096
    other_sum = (len(base_names) - 1) * per_k
    overflow_sz = SRAM_POOL_BUDGET_BYTES - other_sum + 256
    expect_red("pool_overflow_plus_256B", base_names, "SRAM code pool overflow",
               text_sizes={base_names[0]: overflow_sz})

    # 2. Drop pf0/pf1/pf2 prefill hot kernel
    expect_red("missing_prefill_pf0", [n for n in base_names if n != "dsv41_indexer_topk_pf0_gaudi2"],
               "critical Prefill hot kernel(s) dropped")

    # 2b. Drop mega_mhc_s24 decode hot kernel (Wave 4B registration guard)
    expect_red("missing_decode_mega_mhc_s24", [n for n in base_names if n != "dsv41_mega_mhc_s24_gaudi2"],
               "critical Decode hot kernel(s) dropped")

    # 3. Duplicate kernel in kHot[]
    expect_red("duplicate_khot_entry", base_names + [base_names[0]], "duplicate entries in kHot[]")

    # 4. tpc_barrier_in_sram=false
    expect_red("barrier_in_sram_false", base_names, "tpc_barrier_in_sram=true", barrier=False)

    # 5. Missing ELF object
    expect_red("missing_elf_object", base_names, "missing ELF object", text_sizes={base_names[0]: -1})

    # 6. Broken load_tpc_elf wiring
    expect_red("missing_sram_wiring", base_names, "missing `sram_pool_on && is_decode_hot_kernel(name)`",
               wire_ok=False)

    # 7. GREEN at exact budget ceiling (aligned == SRAM_POOL_BUDGET_BYTES)
    exact_sz = SRAM_POOL_BUDGET_BYTES - other_sum
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        obj_dir = _make_fixture(root, base_names, barrier=True, text_sizes={base_names[0]: exact_sz})
        errs, st = audit(root, obj_dir)
        ok = (not errs) and (st["aligned_bytes"] == SRAM_POOL_BUDGET_BYTES)
        print(f"[self-test] {'exact_budget_green':28s}: {'PASS (GREEN)' if ok else 'FAIL'} | {st} {errs}")
        if not ok:
            failures += 1

    return 0 if failures == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="", help="Repo root (defaults to parent of tools/)")
    ap.add_argument("--obj-dir", default="", help="Directory holding compiled TPC .o files (e.g. build/tpc)")
    ap.add_argument("--require-obj-dir", action="store_true", help="Fail if obj-dir is absent")
    ap.add_argument("--self-test", action="store_true", help="Run prove-RED/GREEN fixture tests")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    root = pathlib.Path(args.root).resolve() if args.root else pathlib.Path(__file__).resolve().parent.parent
    obj_dir: pathlib.Path | None = None
    if args.obj_dir:
        obj_dir = pathlib.Path(args.obj_dir)
    elif (root / "build" / "tpc").is_dir():
        obj_dir = root / "build" / "tpc"
    elif args.require_obj_dir:
        print("[check_sram_code_pool_guard] FAIL: --require-obj-dir set but build/tpc missing", file=sys.stderr)
        return 1

    errors, st = audit(root, obj_dir)
    if obj_dir is not None:
        headroom = SRAM_POOL_BUDGET_BYTES - st["aligned_bytes"]
        print(
            f"[check_sram_code_pool_guard] kHot={st['count']} raw={st['raw_bytes']} B "
            f"aligned={st['aligned_bytes']} / {SRAM_POOL_BUDGET_BYTES} B "
            f"(headroom={headroom} B, reserve={TPC_BARRIER_RESERVE_BYTES} B)"
        )
    else:
        print(f"[check_sram_code_pool_guard] kHot={st['count']} [SKIP-ELF: no --obj-dir / build/tpc]")

    if errors:
        for e in errors:
            print(f"[check_sram_code_pool_guard] FAIL: {e}", file=sys.stderr)
        return 1
    print("[check_sram_code_pool_guard] PASS: unified Decode+Prefill SRAM code pool guard clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
