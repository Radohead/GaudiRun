#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible ARCv2 assembler/linker/objdump verifier for OPCODE 12/13."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
EXT_VMA = 0x40006400
REDIR_VMA = 0x40006018
MAX_EXT_BYTES = 4096  # Keeps >198 KiB free inside [0x40006400..0x40038000).


def find_tool(name: str, bin_dir: pathlib.Path | None) -> str:
    if bin_dir is not None:
        cand = bin_dir / name
        if cand.is_file():
            return str(cand)
    return name


def build_env(bin_dir: pathlib.Path | None) -> dict[str, str]:
    env = dict(os.environ)
    if bin_dir is not None:
        lib_cand = bin_dir.parent / "lib" / "x86_64-linux-gnu"
        if lib_cand.is_dir():
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_cand}:{prev}" if prev else str(lib_cand)
    return env


def assemble_and_extract(
    src_s: pathlib.Path,
    ld_script: pathlib.Path | None,
    link_vma: int,
    *,
    defsyms: dict[str, int] | None = None,
    as_bin: str,
    ld_bin: str,
    objcopy_bin: str,
    objdump_bin: str,
    env: dict[str, str],
) -> tuple[bytes, str]:
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        obj_p = tdir / "out.o"
        elf_p = tdir / "out.elf"
        bin_p = tdir / "out.bin"

        subprocess.check_call(
            [as_bin, "-mcpu=archs", "-EL", "-I", str(HERE), str(src_s), "-o", str(obj_p)],
            env=env,
        )
        if ld_script is not None:
            ld_cmd = [ld_bin, "-EL", "-T", str(ld_script)]
        else:
            ld_cmd = [ld_bin, "-EL", "-Ttext", f"0x{link_vma:x}", "-e", "_redirect_entry"]
        for sym, val in (defsyms or {}).items():
            ld_cmd.extend(["--defsym", f"{sym}=0x{val:x}"])
        ld_cmd.extend([str(obj_p), "-o", str(elf_p)])
        subprocess.check_call(ld_cmd, env=env)
        subprocess.check_call(
            [objcopy_bin, "-O", "binary", "-j", ".text", str(elf_p), str(bin_p)],
            env=env,
        )
        blob = bin_p.read_bytes()
        disasm = subprocess.check_output(
            [objdump_bin, "-d", "-m", "ARCv2", "-EL", "-M", "cpu=archs", str(elf_p)],
            env=env,
            text=True,
        )
        return blob, disasm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binutils-dir", default=None, help="Directory holding arc-linux-gnu-{as,ld,objcopy,objdump}")
    ap.add_argument("--out-json", default=None, help="Write assembled hex + sha256 JSON summary")
    ap.add_argument("--dump-disasm", default=None, help="Write full objdump disassembly text file")
    ap.add_argument("--check-patcher", action="store_true", help="Cross-check against tools/arc_fw_isolate_patch.py")
    args = ap.parse_args()

    bin_dir = pathlib.Path(args.binutils_dir) if args.binutils_dir else None
    env = build_env(bin_dir)
    as_bin = find_tool("arc-linux-gnu-as", bin_dir)
    ld_bin = find_tool("arc-linux-gnu-ld", bin_dir)
    objcopy_bin = find_tool("arc-linux-gnu-objcopy", bin_dir)
    objdump_bin = find_tool("arc-linux-gnu-objdump", bin_dir)

    redir_blob, redir_dis = assemble_and_extract(
        HERE / "redirect_to_op12_13.s",
        None,
        REDIR_VMA,
        defsyms={"_op12_13_entry": EXT_VMA},
        as_bin=as_bin,
        ld_bin=ld_bin,
        objcopy_bin=objcopy_bin,
        objdump_bin=objdump_bin,
        env=env,
    )
    if len(redir_blob) != 4:
        print(f"[FAIL] redirect stub must be 4 B, got {len(redir_blob)} B", file=sys.stderr)
        return 1

    results: dict[str, dict] = {}
    disasm_parts = [f"=== REDIRECT STUB @ 0x{REDIR_VMA:08x} ({len(redir_blob)} B) ===\n{redir_dis}"]

    for target, src_name, syms in [
        (
            "eng_tpc_cmpt.bin",
            "op12_13_tpc.s",
            {"_sym_stock_fifo_full": 0x40005C64, "_sym_stock_unexp": 0x40005D74},
        ),
        (
            "eng_mme_cmpt.bin",
            "op12_13_mme.s",
            {"_sym_stock_fifo_full": 0x400058E4, "_sym_stock_unexp": 0x400059F4},
        ),
    ]:
        blob, dis = assemble_and_extract(
            HERE / src_name,
            HERE / "op12_13.ld",
            EXT_VMA,
            defsyms=syms,
            as_bin=as_bin,
            ld_bin=ld_bin,
            objcopy_bin=objcopy_bin,
            objdump_bin=objdump_bin,
            env=env,
        )
        if not (0 < len(blob) <= MAX_EXT_BYTES):
            print(f"[FAIL] {target}: assembled size {len(blob)} B outside (0..{MAX_EXT_BYTES}]", file=sys.stderr)
            return 1
        if "unknown" in dis.lower() or "unimp" in dis.lower():
            print(f"[FAIL] {target}: disassembly contains unknown/unimp instruction", file=sys.stderr)
            return 1
        results[target] = {
            "redirect_vma": f"0x{REDIR_VMA:08x}",
            "redirect_hex": redir_blob.hex(),
            "ext_vma": f"0x{EXT_VMA:08x}",
            "ext_bytes": len(blob),
            "ext_sha256": hashlib.sha256(blob).hexdigest(),
            "ext_hex": blob.hex(),
        }
        disasm_parts.append(f"=== {target} ({src_name}) @ 0x{EXT_VMA:08x} ({len(blob)} B) ===\n{dis}")

    if args.dump_disasm:
        pathlib.Path(args.dump_disasm).write_text("\n".join(disasm_parts), encoding="utf-8")
    if args.out_json:
        pathlib.Path(args.out_json).write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.check_patcher:
        tools_dir = HERE.parent
        sys.path.insert(0, str(tools_dir))
        import arc_fw_isolate_patch as patcher  # type: ignore

        for target, info in results.items():
            cfg = patcher.TARGETS[target]
            if cfg.get("v3_redirect_hex") != info["redirect_hex"]:
                print(
                    f"[FAIL] {target}: v3_redirect_hex mismatch "
                    f"(patcher={cfg.get('v3_redirect_hex')}, asm={info['redirect_hex']})",
                    file=sys.stderr,
                )
                return 1
            if cfg.get("v3_ext_hex") != info["ext_hex"]:
                print(f"[FAIL] {target}: v3_ext_hex mismatch vs assembled output", file=sys.stderr)
                return 1
            if int(cfg.get("v3_ext_expected_len", -1)) != info["ext_bytes"]:
                print(f"[FAIL] {target}: v3_ext_expected_len mismatch", file=sys.stderr)
                return 1
        print("[PASS] build_op12_13 --check-patcher: byte-for-byte parity confirmed (2/2 targets).")

    for target, info in results.items():
        print(
            f"[OK] {target}: redirect={info['redirect_hex']} @ {info['redirect_vma']} | "
            f"ext={info['ext_bytes']} B @ {info['ext_vma']} sha256={info['ext_sha256'][:16]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
