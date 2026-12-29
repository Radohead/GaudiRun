#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated, read-only-source Gaudi2 Engine ARC V2 firmware verifier & patcher.

Design invariants:
  1. NEVER modifies `/opt/habanalabs/engines_fw/` or writes in-place into `--in-dir`.
  2. Fails closed on missing Gaudi2 `.bin` files (SCAL appends `/opt/habanalabs/engines_fw`
     as a fallback search path, so an incomplete isolated directory would silently mix
     patched and stock binaries).
  3. Verifies exact stock metadata (`arc_fw_metadata_t` UUID, `specs_version == 0x1A`,
     section bounds, `hbm_off == 0x802C`), unique 4-byte hook opcode fingerprints, and
     zeroed target HBM region `[0x40005FF0..0x40006000 + len(tramp))` before patching.
  4. Emits an atomic self-contained directory + `arc_fw_manifest.json` (stock/patched
     SHA-256 digests) suitable for per-process `HABANA_SCAL_BIN_PATH`.
  5. `--check-only` performs 100% zero-write inspection of stock firmware.
  6. `--verify-dir` verifies an already-generated isolated directory against its manifest.
  7. `--self-test` executes prove-RED/then-GREEN pure-host unit tests (no HPU needed).

Protocol compatibility:
  `GRT_ARC1` v2 capability header (offset `0x5FF0`, flags `0x7`) and pre-assembled
  SynapseAI 1.24.x ARCv2 trampoline blobs are compatible with Apache-2.0 GaudiRT's
  `ECB_CMD_COND_DESC (9)`, `ECB_CMD_WAIT_SOB (10)`, and `ECB_CMD_LOAD_PRED (11)` ABI.
  Zero vendor `.bin` files are stored in or committed to this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Tuple

CAP_MAGIC = b"GRT_ARC1"
CAP_VERSION = 2
CAP_FLAGS = 0x7  # bit0: COND_DESC(9), bit1: WAIT_SOB(10), bit2: LOAD_PRED(11) + sob_exp
CAP_VERSION_V3 = 3
CAP_FLAGS_V3 = 0x1F  # v2 flags | bit3: LOAD_PRED_HBM(12), bit4: MOE_DISPATCH(13)
CAP_HBM_OFF = 0x5FF0
TRAMP_VMA = 0x40006000
OP12_13_REDIR_VMA = 0x40006018
OP12_13_EXT_VMA = 0x40006400
HBM_VMA_BASE = 0x40000000
HBM_META_COPY_OFF = 0x38000

ARC_FW_SPECS_VERSION = 0x1A
ENG_FW_UUID = (0x8535BF20, 0x8E5640A3, 0xA4EAA098, 0x2C1B6DF2)
SCHED_FW_UUID = (0x326A7AF9, 0x68B04180, 0xA7E6FA9C, 0xA83A9E05)

ENG_DCCM_SIZE = 0x8000
SCHED_DCCM_SIZE = 0x10000
ARC_HBM_SIZE = 0x40000
HEADER_SIZE = 0x2C

# Exact Gaudi2 firmware image set referenced by tools/scal-g2m*.json (17 images).
REQUIRED_GAUDI2_ENG_BINS = (
    "eng_edma_cmpt.bin",
    "eng_edma_nic_pm.bin",
    "eng_edma_nic_slave.bin",
    "eng_edma_nic_sm.bin",
    "eng_mme_cmpt.bin",
    "eng_nic_scale_out.bin",
    "eng_nic_scale_up.bin",
    "eng_pdma_rx.bin",
    "eng_pdma_tx.bin",
    "eng_rot.bin",
    "eng_tpc_cmpt.bin",
)
REQUIRED_GAUDI2_SCHED_BINS = (
    "sched_cmpt_media.bin",
    "sched_garbage_reduction.bin",
    "sched_scaleout_recv.bin",
    "sched_scaleout_send.bin",
    "sched_scaleup_recv.bin",
    "sched_scaleup_send.bin",
)
REQUIRED_GAUDI2_BINS = REQUIRED_GAUDI2_ENG_BINS + REQUIRED_GAUDI2_SCHED_BINS

# Verified SynapseAI 1.24.x Gaudi2 Engine ARC hook fingerprints & trampolines.
# Note: SynapseAI 1.24.x uses ECB_CMD_STATIC_DESC_V2 = 5 (legacy headers used 4),
# hence `cmp_s r1, 5` -> opcode bytes `3475`.
TARGETS = {
    "eng_tpc_cmpt.bin": {
        "hbm_off": 0x802C,
        "hook_vma": 0x40005C12,
        "orig_hook_bytes": bytes.fromhex("3475b0f4"),
        "stock_desc_vma": 0x40005C16,
        "stock_fifo_full_vma": 0x40005C64,
        "stock_unexp_vma": 0x40005D74,
        "jmp_hex": "f1030000",
        "tramp_hex": (
            "34751604c1ff89e1140001008ae1e60001008be18c0101005d05cfff17c1fa11"
            "8180e8da2d2082001b098000d3720000fe0012000100a4b800a740240c133905"
            "cffff5425322c1020a23800f0000ff0f2909c0000a23800f0080003015234100"
            "001101004421410041284301442343000721c180760001002d208d0f00009001"
            "450d10106e4134160320314bc3b988e1d403c1ff4128410716214120d4110100"
            "ed437961c647001b6000d64500196003de45001921003416012024715321c100"
            "341e402027089601412a0103532181010a23800f0080007e1423430000130101"
            "412acd04b961001b440040240c138904cfff3f08570117c1fa118180e8da2d20"
            "82001d098000d3720000fe0010000100a4b800a740240c125d04cfff41280204"
            "53228103ed436908d7075500000033089601412801045321c1020a23800f0080"
            "00301523410000110100442141004128c301442343000721c180400001004128"
            "0102532181010a23800f0080007e142343000013010125091000ed4300130d08"
            "53258d13f90d44901100000000130d0853258d13f90d419040240c12d903cfff"
            "17c1fa118180e8da2d2082001b098000d3720000fe0012000100a4b800a74024"
            "0c12b503cfff2a23800f00803001bfe3180002002a23800f008034010a21800f"
            "0010ffff290b40004a23c00f2b23800f008030010a23800f0010ffff2b23800f"
            "008034012a23800f008034011f0856010a21800f0080007e0a22800f0080007f"
            "6c700419d000ff0984800a23800f0080382674412471c2b9081b40004c712b22"
            "800f0000010da1870a22800f001100005d652b25801f0000020d412882055322"
            "4201402a02020a25801f00800030ba622b22800f0000040d4128020453224201"
            "4471402a02022b22800f0000070d98494c71002a420064414b791e0002002a25"
            "801f0000200d4b7df607c1ff2b25801f0000400da5794679001b400040240c12"
            "b502cfff"
        ),
        "expected_tramp_len": 708,
        "v3_expected_orig_redir_hex": "5d05cfff",
        "v3_redirect_hex": "e9030000",
        "v3_ext_expected_len": 1264,
        "v3_ext_hex": (
            "8ce1100001008de1cc0101006901cfff17c1fa118180412802028422c30f1d09"
            "8000d3720000fe0010000100a4b800a740240c124101cfff4128020453224201"
            "4471402a0202412881055321410140290102002183000f0ec570000000407101"
            "0000ed438b23c38f6401020009089e019d000000412801075321810016214120"
            "d4110d00d81101000025cd10090dc510402141000425831fff0fffff00238200"
            "0d0e85700010000025010000412d0d174425cd132a22800f008060011d0a4103"
            "2a22800f00806401110a41002a22800f00807801290a10002b25801f00806001"
            "2b21800f008064014a2200002b22800f008078012a22800f008064010a22800f"
            "0060000000238d002100000000238100bd09c400b90e4470001000000a22800f"
            "0050000000238d001f085e010a21800f0080007e0a22800f0080007f6c700419"
            "d000ff098c800a23800f0080382674412471c2b9081b40004c712b22800f0000"
            "010d2b25801f0000020d4128820553224201402a02020a25801f00800030ba62"
            "2b22800f0000040d41280204532242014471402a02022b22800f0000070d9849"
            "4c71002a420064414b791e0002002a25801f0000200d4b7df607c1ff2b25801f"
            "0000400da5794679001b400040240c12a5078fff17c1fa118180412882028422"
            "c30f1d098000d3720000fe0010000100a4b800a740240c137d078fff41284101"
            "4421c1000909d100a50200000a21800f0080107f001900010419400108198001"
            "0c19c0011019000214194002181980024128850453250502a4714128c7014427"
            "c701e47108170910412901168421c30f402901020a26800f0080003000264600"
            "402d420080220100002682000d0e84700080007009000000ff0100004128c106"
            "4421c10116214120d411080004170210002088108a22021009089e078a220410"
            "0a23800f0080007f0413010009095100f10000004b0990004c70001b8000081b"
            "80000c1b8000412841014421c1000b0991000b000000d50000005321cd128c70"
            "0026820f0000400000120101130d4410402282008471f50c4c81b10000001816"
            "01007d091000790e44700000ff1f0413022034160d20524dc3ba770a10021416"
            "02000020821010160320001ba00018160320001b60001c160320001b2100a571"
            "5325c210341e80202708de0741290113532181010a23800f0080007e14234300"
            "001301011c1602005961001b44000a23800f0080007f4c71081b80000a23800f"
            "0080007f4c710c1b8000ef0000000a23800f0080007f4c72041b80002b010000"
            "00130400070000008c70cf0c45011426010140110201bd0a10002c7042274d00"
            "170d101014264300001303010b0b85002471f5094c8310160200990a1000950a"
            "84100413032034160d20734dc3bbc90b10021a24c301002343008c2204900e00"
            "0100402bc3010b000000402b03020020c310101601200019e000181601200019"
            "a0001c16012000192100a5715325c210341e80200a23800f0080007f08130100"
            "2471081b40002d08de0741290113532181010a23800f0080007e142343000013"
            "01014129c214532202015961001b440084713f0c4c810a23800f0080007f4c70"
            "001b8000041b80000a21800f0080107f0011040004110500081106000c110700"
            "101108001411090018110a0040240c13c5048fff0a23800f0080007f001b0001"
            "4c71041b80000a21800f0080107f0011040004110500081106000c1107001011"
            "08001411090018110a007d038fffe078"
        ),
    },
    "eng_mme_cmpt.bin": {
        "hbm_off": 0x802C,
        "hook_vma": 0x4000588E,
        "orig_hook_bytes": bytes.fromhex("3475b2f4"),
        "stock_desc_vma": 0x40005892,
        "stock_fifo_full_vma": 0x400058E4,
        "stock_unexp_vma": 0x400059F4,
        "jmp_hex": "75070000",
        "tramp_hex": (
            "34759200c1ff89e1140001008ae1e80001008be190010100dd01cfff00168170"
            "034005a0e8da2d2082001d098000d3720000fe0010000100a4b800a740240c13"
            "b501cffff5425322c1020a23800f0000ff0f2b09c0000a23800f008000301523"
            "4100001101004421410041284301442343000721c180780001002d208d0f0000"
            "9001470d10102e4134140320314bc3b988e15400c1ff4128410716264120d411"
            "0100ed4379618647001b60009645001960039e45001921003414012024715321"
            "c100341c402029089601412a0103532181010a23800f0080007e142343000013"
            "0101412acd04b961001b440040240c130501cfff3f08570100168170034005a0"
            "e8da2d2082001d098000d3720000fe0010000100a4b800a740240c12d900cfff"
            "4128020453228103ed436908d7075500000033089601412801045321c1020a23"
            "800f008000301523410000110100442141004128c301442343000721c1804000"
            "010041280102532181010a23800f0080007e142343000013010125091000ed43"
            "00130d0853258d13f90d44901100000000130d0853258d13f90d419040240c12"
            "5500cfff00168170034005a0e8da2d2082001d098000d3720000fe0010000100"
            "a4b800a740240c122d00cfff2a23800f00803001bfe31a0002002a23800f0080"
            "34010a21800f0010ffff2b0b40004a23c00f2b23800f008030010a23800f0010"
            "ffff2b23800f008034012a23800f00803401210856010a21800f0080007e0a22"
            "800f0080007f6c700419d000fd0984800a23800f0080a02074412471c2b9081b"
            "40004c712b22800f0000010da1870a22800f001100005d652b25801f0000020d"
            "4128820553224201402a02020a25801f00800030ba622b22800f0000040d4128"
            "0204532242014471402a02022b22800f0000070d98494c71002a420064414b79"
            "1c0002002a25801f0000200d4b7df807c1ff2b25801f0000400da5794679001b"
            "400040240c1231078fff"
        ),
        "expected_tramp_len": 714,
        "v3_expected_orig_redir_hex": "dd01cfff",
        "v3_redirect_hex": "e9030000",
        "v3_ext_expected_len": 1268,
        "v3_ext_hex": (
            "8ce1100001008de1ce010100e9058fff00168170034005a0412802028422c30f"
            "1b098000d3720000fe0012000100a4b800a740240c12c1058fff412802045322"
            "42014471402a0202412881055321410140290102002183000d0ec57000000040"
            "6f010000ed438b23c38f660102000b089e019f00000041280107532181001626"
            "4120d4110d00d81101000025cd100b0dc510402141000425831fff0fffff0023"
            "82000f0e85700010000027010000412d0d174425cd132a22800f008060011f0a"
            "41032a22800f00806401130a41002a22800f008078012b0a10002b25801f0080"
            "60012b21800f008064014a2200002b22800f008078012a22800f008064010a22"
            "800f0060000000238d002300000000238100bf09c400bb0e4470001000000a22"
            "800f0050000000238d0021085e010a21800f0080007e0a22800f0080007f6c70"
            "0419d000fd098c800a23800f0080a02074412471c2b9081b40004c712b22800f"
            "0000010d2b25801f0000020d4128820553224201402a02020a25801f00800030"
            "ba622b22800f0000040d41280204532242014471402a02022b22800f0000070d"
            "98494c71002a420064414b791c0002002a25801f0000200d4b7df807c1ff2b25"
            "801f0000400da5794679001b400040240c1225048fff00168170034005a04128"
            "82028422c30f1d098000d3720000fe0010000100a4b800a740240c13f9038fff"
            "412841014421c1000909d100a50200000a21800f0080107f0019000104194001"
            "081980010c19c0011019000214194002181980024128850453250502a4714128"
            "c7014427c701e47108170910412901168421c30f402901020a26800f00800030"
            "00264600402d420080220100002682000d0e84700080007009000000ff010000"
            "4128c1064421c10116264120d411080004170210002088108a22021009089e07"
            "8a2204100a23800f0080007f0413010009095100f10000004b0990004c70001b"
            "8000081b80000c1b8000412841014421c1000b0991000b000000d50000005321"
            "cd128c700026820f0000400000120101130d4410402282008471f50c4c81b100"
            "0000181601007d091000790e44700000ff1f0411022034140d20524dc3ba770a"
            "1002141602000020821010140320001ba00018140320001b60001c140320001b"
            "2100a5715325c210341c80202708de0741290113532181010a23800f0080007e"
            "14234300001301011c1602005961001b44000a23800f0080007f4c71081b8000"
            "0a23800f0080007f4c710c1b8000ef0000000a23800f0080007f4c72041b8000"
            "2b01000000130400070000008c70cf0c45011426010140110201bd0a10002c70"
            "42274d00170d101014264300001303010b0b85002471f5094c8310160200990a"
            "1000950a84100411032034140d20734dc3bbc90b10021a24c301002343008c22"
            "04900e000100402bc3010b000000402b03020020c310101401200019e0001814"
            "01200019a0001c14012000192100a5715325c210341c80200a23800f0080007f"
            "081301002471081b40002d08de0741290113532181010a23800f0080007e1423"
            "4300001301014129c214532202015961001b440084713f0c4c810a23800f0080"
            "007f4c70001b8000041b80000a21800f0080107f001104000411050008110600"
            "0c110700101108001411090018110a0040240c1341018fff0a23800f0080007f"
            "001b00014c71041b80000a21800f0080107f0011040004110500081106000c11"
            "0700101108001411090018110a00f9074fffe078"
        ),
    },
}

MANIFEST_FILENAME = "arc_fw_manifest.json"
SYSTEM_FW_FORBIDDEN_ROOT = "/opt/habanalabs"
GAUDI2_DATA_SRAM_USABLE_2P5M = (48 * 1024 * 1024) - 2048 - (2560 * 1024)
RESERVED_COMPUTE_FENCES = {59, 60, 61, 62, 63}
RESERVED_RECIPE_BASES = {5, 6, 7}
PRED_ALWAYS = 0x0FFF
MAX_PRED_LINES = 64
MAX_EPOCH_OPS = 4096
MAX_STATIC_ECB_BYTES = 128 * 1024


class FwIsolationError(RuntimeError):
    """Fail-closed validation or isolation safety violation."""


@dataclass(frozen=True)
class ArcFwMetadata:
    uuid: Tuple[int, int, int, int]
    specs_version: int
    major_version: int
    minor_version: int
    hbm_size: int
    hbm_offset: int
    dccm_size: int
    dccm_offset: int


def sha256_bytes(data: bytes | bytearray) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_arc_fw_metadata(raw: bytes | bytearray, name: str) -> ArcFwMetadata:
    if len(raw) < HEADER_SIZE:
        raise FwIsolationError(f"{name}: file too small ({len(raw)} B < {HEADER_SIZE} B)")
    vals = struct.unpack_from("<11I", raw, 0)
    meta = ArcFwMetadata(
        uuid=(vals[0], vals[1], vals[2], vals[3]),
        specs_version=vals[4],
        major_version=vals[5],
        minor_version=vals[6],
        hbm_size=vals[7],
        hbm_offset=vals[8],
        dccm_size=vals[9],
        dccm_offset=vals[10],
    )
    is_eng = name.startswith("eng_")
    expected_uuid = ENG_FW_UUID if is_eng else SCHED_FW_UUID
    expected_dccm = ENG_DCCM_SIZE if is_eng else SCHED_DCCM_SIZE
    if meta.uuid != expected_uuid:
        raise FwIsolationError(f"{name}: unexpected UUID {meta.uuid} (expected {expected_uuid})")
    if meta.specs_version != ARC_FW_SPECS_VERSION:
        raise FwIsolationError(
            f"{name}: specs_version 0x{meta.specs_version:x} != expected 0x{ARC_FW_SPECS_VERSION:x}"
        )
    if meta.dccm_offset != HEADER_SIZE:
        raise FwIsolationError(f"{name}: dccm_offset 0x{meta.dccm_offset:x} != 0x{HEADER_SIZE:x}")
    if meta.dccm_size != expected_dccm:
        raise FwIsolationError(f"{name}: dccm_size 0x{meta.dccm_size:x} != 0x{expected_dccm:x}")
    if meta.hbm_size != ARC_HBM_SIZE:
        raise FwIsolationError(f"{name}: hbm_size 0x{meta.hbm_size:x} != 0x{ARC_HBM_SIZE:x}")
    if meta.hbm_offset != HEADER_SIZE + expected_dccm:
        raise FwIsolationError(
            f"{name}: hbm_offset 0x{meta.hbm_offset:x} != 0x{HEADER_SIZE + expected_dccm:x}"
        )
    expected_total = meta.hbm_offset + meta.hbm_size
    if len(raw) != expected_total:
        raise FwIsolationError(f"{name}: size {len(raw)} B != expected {expected_total} B")
    return meta


def validate_safe_out_dir(in_dir: pathlib.Path, out_dir: pathlib.Path) -> None:
    """Refuse in-place writes and any path inside `/opt/habanalabs`."""
    in_real = os.path.realpath(str(in_dir))
    out_real = os.path.realpath(str(out_dir))
    if out_real == in_real:
        raise FwIsolationError(f"Refusing in-place output: out_dir == in_dir ({out_real})")
    # Guard on both raw POSIX form and realpath form (handles symlinks).
    for cand in (str(out_dir).replace("\\", "/"), out_real.replace("\\", "/")):
        if cand == SYSTEM_FW_FORBIDDEN_ROOT or cand.startswith(SYSTEM_FW_FORBIDDEN_ROOT + "/"):
            raise FwIsolationError(f"Refusing to write inside system directory {SYSTEM_FW_FORBIDDEN_ROOT}: {cand}")
    # Also forbid writing output into a subdirectory of in_dir or vice versa.
    in_norm = in_real.rstrip("\\/")
    out_norm = out_real.rstrip("\\/")
    if out_norm.startswith(in_norm + os.sep):
        raise FwIsolationError(f"Refusing nested out_dir inside in_dir: {out_real}")


def find_free_hbm_bytes(raw: bytes | bytearray, hbm_off: int, start_rel: int) -> int:
    end = min(HBM_META_COPY_OFF, len(raw) - hbm_off)
    if start_rel >= end:
        return 0
    for rel in range(start_rel, end):
        if raw[hbm_off + rel] != 0:
            return rel - start_rel
    return end - start_rel


def validate_stock_dir(in_dir: pathlib.Path) -> Dict[str, dict]:
    if not in_dir.is_dir():
        raise FwIsolationError(f"Input directory does not exist: {in_dir}")
    missing = [fn for fn in REQUIRED_GAUDI2_BINS if not (in_dir / fn).is_file()]
    if missing:
        raise FwIsolationError(
            f"Incomplete Gaudi2 firmware directory {in_dir}; missing {len(missing)} required file(s): "
            f"{', '.join(missing)}"
        )

    report: Dict[str, dict] = {}
    for fn in REQUIRED_GAUDI2_BINS:
        raw = (in_dir / fn).read_bytes()
        meta = parse_arc_fw_metadata(raw, fn)
        entry: dict = {
            "size": len(raw),
            "sha256": sha256_bytes(raw),
            "specs_version": meta.specs_version,
            "major_version": meta.major_version,
            "minor_version": meta.minor_version,
            "hbm_off": meta.hbm_offset,
            "dccm_size": meta.dccm_size,
        }
        if fn in TARGETS:
            cfg = TARGETS[fn]
            tramp = bytes.fromhex(cfg["tramp_hex"])
            jmp = bytes.fromhex(cfg["jmp_hex"])
            if len(tramp) != cfg["expected_tramp_len"] or len(jmp) != 4:
                raise FwIsolationError(f"{fn}: internal trampoline blob length mismatch")
            if meta.hbm_offset != cfg["hbm_off"]:
                raise FwIsolationError(
                    f"{fn}: hbm_off 0x{meta.hbm_offset:x} != expected 0x{cfg['hbm_off']:x}"
                )
            hook_rel = cfg["hook_vma"] - HBM_VMA_BASE
            hook_off = meta.hbm_offset + hook_rel
            actual_hook = bytes(raw[hook_off : hook_off + 4])
            if actual_hook != cfg["orig_hook_bytes"]:
                raise FwIsolationError(
                    f"{fn}: stock hook mismatch at 0x{cfg['hook_vma']:x}: "
                    f"got {actual_hook.hex()}, expected {cfg['orig_hook_bytes'].hex()}"
                )
            # Confirm hook byte sequence is unique across the HBM code section.
            hbm_slice = raw[meta.hbm_offset : meta.hbm_offset + meta.hbm_size]
            first_hit = hbm_slice.find(cfg["orig_hook_bytes"])
            second_hit = hbm_slice.find(cfg["orig_hook_bytes"], first_hit + 1)
            if first_hit != hook_rel or second_hit != -1:
                raise FwIsolationError(
                    f"{fn}: hook pattern is not unique at expected VMA 0x{cfg['hook_vma']:x}"
                )
            # Verify [0x5FF0..0x6000 + len(tramp)) is completely zeroed.
            cap_off = meta.hbm_offset + CAP_HBM_OFF
            tramp_off = meta.hbm_offset + (TRAMP_VMA - HBM_VMA_BASE)
            if any(raw[cap_off : tramp_off + len(tramp)]):
                raise FwIsolationError(
                    f"{fn}: target HBM region [0x5FF0..0x{0x6000 + len(tramp):x}) is not zeroed"
                )
            entry["hook_vma"] = f"0x{cfg['hook_vma']:08x}"
            entry["hook_orig_hex"] = actual_hook.hex()
            entry["tramp_bytes"] = len(tramp)
            entry["free_hbm_bytes_from_5ff0"] = find_free_hbm_bytes(raw, meta.hbm_offset, CAP_HBM_OFF)
        report[fn] = entry
    return report


def patch_to_isolated_dir(in_dir: pathlib.Path, out_dir: pathlib.Path, version: int = CAP_VERSION) -> dict:
    if version not in (CAP_VERSION, CAP_VERSION_V3):
        raise FwIsolationError(f"Unsupported ARC patch version: {version} (expected 2 or 3)")
    validate_safe_out_dir(in_dir, out_dir)
    stock_report = validate_stock_dir(in_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap_ver = version
    cap_flags = CAP_FLAGS_V3 if version == CAP_VERSION_V3 else CAP_FLAGS
    cap_record = struct.pack("<8sII", CAP_MAGIC, cap_ver, cap_flags)
    assert len(cap_record) == 16

    manifest_files: Dict[str, dict] = {}
    patched_count = 0
    copied_count = 0

    for fn in REQUIRED_GAUDI2_BINS:
        src = in_dir / fn
        dst = out_dir / fn
        tmp = out_dir / (fn + ".tmp")
        if fn in TARGETS:
            cfg = TARGETS[fn]
            raw = bytearray(src.read_bytes())
            hbm_off = cfg["hbm_off"]
            hook_off = hbm_off + (cfg["hook_vma"] - HBM_VMA_BASE)
            cap_off = hbm_off + CAP_HBM_OFF
            tramp_off = hbm_off + (TRAMP_VMA - HBM_VMA_BASE)
            jmp_bytes = bytes.fromhex(cfg["jmp_hex"])
            tramp_bytes = bytearray(bytes.fromhex(cfg["tramp_hex"]))

            free_after_vma = TRAMP_VMA + len(tramp_bytes)
            ext_bytes_len = 0
            ext_sha = ""
            if version == CAP_VERSION_V3:
                redir_rel = OP12_13_REDIR_VMA - TRAMP_VMA
                orig_redir = bytes(tramp_bytes[redir_rel : redir_rel + 4])
                exp_orig_redir = bytes.fromhex(cfg["v3_expected_orig_redir_hex"])
                if orig_redir != exp_orig_redir:
                    raise FwIsolationError(
                        f"{fn}: v2 fallback branch mismatch at 0x{OP12_13_REDIR_VMA:08x}: "
                        f"got {orig_redir.hex()}, expected {exp_orig_redir.hex()}"
                    )
                new_redir = bytes.fromhex(cfg["v3_redirect_hex"])
                ext_blob = bytes.fromhex(cfg["v3_ext_hex"])
                if len(new_redir) != 4 or len(ext_blob) != cfg["v3_ext_expected_len"]:
                    raise FwIsolationError(f"{fn}: internal v3 blob length mismatch")
                ext_off = hbm_off + (OP12_13_EXT_VMA - HBM_VMA_BASE)
                if any(raw[ext_off : ext_off + len(ext_blob)]):
                    raise FwIsolationError(
                        f"{fn}: target v3 HBM region [0x{OP12_13_EXT_VMA:08x}..+0x{len(ext_blob):x}) not zeroed"
                    )
                tramp_bytes[redir_rel : redir_rel + 4] = new_redir
                raw[ext_off : ext_off + len(ext_blob)] = ext_blob
                free_after_vma = OP12_13_EXT_VMA + len(ext_blob)
                ext_bytes_len = len(ext_blob)
                ext_sha = sha256_bytes(ext_blob)

            raw[hook_off : hook_off + 4] = jmp_bytes
            raw[cap_off : cap_off + 16] = cap_record
            raw[tramp_off : tramp_off + len(tramp_bytes)] = tramp_bytes
            tmp.write_bytes(raw)
            os.replace(tmp, dst)
            patched_sha = sha256_bytes(raw)
            entry = {
                "role": "patched",
                "size": len(raw),
                "stock_sha256": stock_report[fn]["sha256"],
                "patched_sha256": patched_sha,
                "hook_vma": f"0x{cfg['hook_vma']:08x}",
                "tramp_vma": f"0x{TRAMP_VMA:08x}",
                "tramp_bytes": len(tramp_bytes),
                "free_hbm_bytes_after_tramp": find_free_hbm_bytes(
                    raw, hbm_off, free_after_vma - HBM_VMA_BASE
                ),
            }
            if version == CAP_VERSION_V3:
                entry["v3_redirect_vma"] = f"0x{OP12_13_REDIR_VMA:08x}"
                entry["v3_ext_vma"] = f"0x{OP12_13_EXT_VMA:08x}"
                entry["v3_ext_bytes"] = ext_bytes_len
                entry["v3_ext_sha256"] = ext_sha
            manifest_files[fn] = entry
            patched_count += 1
        else:
            data = src.read_bytes()
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            digest = sha256_bytes(data)
            manifest_files[fn] = {
                "role": "copied_stock",
                "size": len(data),
                "stock_sha256": digest,
                "patched_sha256": digest,
            }
            copied_count += 1

    manifest = {
        "schema_version": 2 if version == CAP_VERSION_V3 else 1,
        "cap_magic": CAP_MAGIC.decode("ascii"),
        "cap_version": cap_ver,
        "cap_flags": cap_flags,
        "cap_hbm_off": f"0x{CAP_HBM_OFF:x}",
        "tramp_vma": f"0x{TRAMP_VMA:08x}",
        "specs_version": ARC_FW_SPECS_VERSION,
        "patched_count": patched_count,
        "copied_stock_count": copied_count,
        "total_gaudi2_bins": len(REQUIRED_GAUDI2_BINS),
        "files": manifest_files,
    }
    if version == CAP_VERSION_V3:
        manifest["v3_redirect_vma"] = f"0x{OP12_13_REDIR_VMA:08x}"
        manifest["v3_ext_vma"] = f"0x{OP12_13_EXT_VMA:08x}"
    tmp_mf = out_dir / (MANIFEST_FILENAME + ".tmp")
    tmp_mf.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_mf, out_dir / MANIFEST_FILENAME)
    return manifest


def verify_isolated_dir(out_dir: pathlib.Path) -> dict:
    """Fail-closed verifier for an isolated HABANA_SCAL_BIN_PATH directory."""
    if not out_dir.is_dir():
        raise FwIsolationError(f"Isolated directory does not exist: {out_dir}")
    mf_path = out_dir / MANIFEST_FILENAME
    if not mf_path.is_file():
        raise FwIsolationError(f"Missing manifest: {mf_path}")
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    mf_ver = int(manifest.get("cap_version", 0))
    mf_flags = int(manifest.get("cap_flags", 0))
    req_flags = CAP_FLAGS_V3 if mf_ver == CAP_VERSION_V3 else CAP_FLAGS
    if (
        manifest.get("cap_magic") != CAP_MAGIC.decode("ascii")
        or mf_ver not in (CAP_VERSION, CAP_VERSION_V3)
        or (mf_flags & req_flags) != req_flags
    ):
        raise FwIsolationError(f"Manifest capability mismatch in {mf_path}")

    files_meta = manifest.get("files", {})
    for fn in REQUIRED_GAUDI2_BINS:
        fp = out_dir / fn
        if not fp.is_file():
            raise FwIsolationError(f"Isolated dir incomplete; missing {fn}")
        if fn not in files_meta:
            raise FwIsolationError(f"Manifest missing entry for {fn}")
        expected_sha = files_meta[fn]["patched_sha256"]
        actual_sha = sha256_file(fp)
        if actual_sha != expected_sha:
            raise FwIsolationError(
                f"{fn}: SHA-256 mismatch (got {actual_sha}, expected {expected_sha})"
            )
        raw = fp.read_bytes()
        meta = parse_arc_fw_metadata(raw, fn)
        if fn in TARGETS:
            cfg = TARGETS[fn]
            cap_off = meta.hbm_offset + CAP_HBM_OFF
            magic, ver, flags = struct.unpack_from("<8sII", raw, cap_off)
            if magic != CAP_MAGIC or ver != mf_ver or (flags & req_flags) != req_flags:
                raise FwIsolationError(
                    f"{fn}: invalid capability record magic={magic!r} ver={ver} flags=0x{flags:x}"
                )
            hook_off = meta.hbm_offset + (cfg["hook_vma"] - HBM_VMA_BASE)
            actual_jmp = raw[hook_off : hook_off + 4]
            if actual_jmp != bytes.fromhex(cfg["jmp_hex"]):
                raise FwIsolationError(f"{fn}: hook jump bytes mismatch")
            if mf_ver == CAP_VERSION_V3:
                redir_off = meta.hbm_offset + (OP12_13_REDIR_VMA - HBM_VMA_BASE)
                if raw[redir_off : redir_off + 4] != bytes.fromhex(cfg["v3_redirect_hex"]):
                    raise FwIsolationError(f"{fn}: v3 redirect branch mismatch at 0x{OP12_13_REDIR_VMA:08x}")
                ext_off = meta.hbm_offset + (OP12_13_EXT_VMA - HBM_VMA_BASE)
                exp_ext = bytes.fromhex(cfg["v3_ext_hex"])
                if raw[ext_off : ext_off + len(exp_ext)] != exp_ext:
                    raise FwIsolationError(f"{fn}: v3 OPCODE 12/13 extension blob mismatch")
        else:
            if files_meta[fn]["stock_sha256"] != actual_sha:
                raise FwIsolationError(f"{fn}: non-target image diverged from stock SHA-256")
    return manifest


# ---------------------------------------------------------------------------
# Pure-Python wire-format & safety-guard mirror of include/g2m/arc_v2_dispatch.hpp
# (Used by --self-test for bit-exact cross-verification on zero-C++-compiler hosts.)
# ---------------------------------------------------------------------------

def ref_encode_cond_desc(
    cpu_index: int,
    size: int,
    addr_index: int,
    addr_offset: int,
    pred_word_idx: int,
    sob_slot: int,
    sob_inc: int,
    *,
    yield_bit: bool = False,
    invert: bool = False,
    has_sob_inc: bool = False,
) -> bytes:
    if not (0 <= cpu_index <= 0xFE):
        raise ValueError("cpu_index out of range")
    if not (0 <= size <= 0x1FFF):
        raise ValueError("size out of 13-bit range")
    if not (0 <= addr_index <= 0x7):
        raise ValueError("addr_index out of 3-bit range")
    if not (0 <= pred_word_idx <= PRED_ALWAYS):
        raise ValueError("pred_word_idx out of 12-bit range")
    if not (0 <= sob_slot <= 127):
        raise ValueError("sob_slot out of [0..127]")
    if not (0 <= sob_inc <= 8191):
        raise ValueError("sob_inc out of [0..8191]")
    w0 = (
        9
        | ((1 if yield_bit else 0) << 4)
        | ((1 if invert else 0) << 5)
        | ((1 if has_sob_inc else 0) << 6)
        | ((cpu_index & 0xFF) << 8)
        | ((size & 0x1FFF) << 16)
        | ((addr_index & 0x7) << 29)
    )
    w2 = (pred_word_idx & 0xFFF) | ((sob_slot & 0x7F) << 12) | ((sob_inc & 0x1FFF) << 19)
    return struct.pack("<III", w0, addr_offset & 0xFFFFFFFF, w2)


def ref_encode_wait_sob_exp(
    sob_slot: int,
    sob_lbu_addr: int,
    pred_word_idx: int = PRED_ALWAYS,
    *,
    yield_bit: bool = False,
    cond_gate: bool = False,
    invert: bool = False,
) -> bytes:
    if not (0 <= sob_slot <= 127):
        raise ValueError("sob_slot out of [0..127]")
    if not (0xF8000000 <= sob_lbu_addr <= 0xFFFFFFFF):
        raise ValueError("sob_lbu_addr not in Gaudi2 CFG LBU [0xF8000000..0xFFFFFFFF]")
    if not (0 <= pred_word_idx <= PRED_ALWAYS):
        raise ValueError("pred_word_idx out of 12-bit range")
    w0 = (
        10
        | ((1 if yield_bit else 0) << 4)
        | (1 << 5)
        | ((1 if cond_gate else 0) << 6)
        | ((1 if invert else 0) << 7)
        | ((sob_slot & 0x7F) << 8)
        | ((pred_word_idx & 0xFFF) << 16)
    )
    return struct.pack("<II", w0, sob_lbu_addr)


def ref_encode_load_pred(
    cpu_index: int,
    num_lines: int,
    dst_line_slot: int,
    sram_byte_off: int,
    data_sram_usable_bytes: int = GAUDI2_DATA_SRAM_USABLE_2P5M,
    *,
    yield_bit: bool = False,
    reset_sobs: bool = False,
) -> bytes:
    if not (1 <= num_lines <= MAX_PRED_LINES):
        raise ValueError("num_lines out of [1..64]")
    if dst_line_slot < 0 or dst_line_slot + num_lines > MAX_PRED_LINES:
        raise ValueError("dst_line_slot + num_lines > 64")
    if (sram_byte_off & 255) != 0:
        raise ValueError("sram_byte_off must be 256B aligned")
    total_bytes = num_lines * 256
    if sram_byte_off < 0 or sram_byte_off + total_bytes > data_sram_usable_bytes:
        raise ValueError("LOAD_PRED range exceeds data_sram_usable_bytes")
    w0 = (
        11
        | ((1 if yield_bit else 0) << 4)
        | ((1 if reset_sobs else 0) << 5)
        | ((cpu_index & 0xFF) << 8)
        | (((num_lines - 1) & 0x3F) << 16)
        | ((dst_line_slot & 0x3F) << 22)
    )
    return struct.pack("<II", w0, sram_byte_off)


def ref_encode_load_pred_hbm(
    cpu_index: int,
    num_lines: int,
    dst_line_slot: int,
    hbm_byte_off: int,
    *,
    addr_index: int = 4,
    use_region5: bool = False,
    yield_bit: bool = False,
    reset_sobs: bool = False,
) -> bytes:
    if not (0 <= cpu_index <= 0xFE):
        raise ValueError("cpu_index out of range")
    if not (1 <= num_lines <= MAX_PRED_LINES):
        raise ValueError("num_lines out of [1..64]")
    if dst_line_slot < 0 or dst_line_slot + num_lines > MAX_PRED_LINES:
        raise ValueError("dst_line_slot + num_lines > 64")
    if (hbm_byte_off & 255) != 0 or hbm_byte_off < 0:
        raise ValueError("hbm_byte_off must be 256B aligned and non-negative")
    if addr_index in RESERVED_RECIPE_BASES or not (0 <= addr_index <= 7):
        raise ValueError("addr_index invalid or collides with reserved [5..7]")
    if hbm_byte_off + num_lines * 256 > 0x10000000:
        raise ValueError("LOAD_PRED_HBM crosses 256 MiB HBM window boundary")
    w0 = (
        12
        | ((1 if yield_bit else 0) << 4)
        | ((1 if reset_sobs else 0) << 5)
        | ((1 if use_region5 else 0) << 6)
        | ((cpu_index & 0xFF) << 8)
        | (((num_lines - 1) & 0x3F) << 16)
        | ((dst_line_slot & 0x3F) << 22)
        | ((addr_index & 0x7) << 28)
    )
    return struct.pack("<II", w0, hbm_byte_off)


def ref_encode_moe_dispatch(
    cpu_index: int,
    mode: int,
    num_tiers: int,
    e_count: int,
    table_off: int,
    m_cap: int,
    sob_slot: int,
    sob_inc_per_job: int,
    *,
    addr_index: int = 4,
    entry_size_256: bool = False,
    has_sob_inc: bool = True,
    pred_slot_base: int = 0,
    yield_bit: bool = False,
) -> bytes:
    if not (0 <= cpu_index <= 0xFE):
        raise ValueError("cpu_index out of range")
    if mode not in (0, 1, 2):
        raise ValueError("mode must be 0/1/2 (3 reserved)")
    if not (1 <= num_tiers <= 8):
        raise ValueError("num_tiers must be in [1..8]")
    if not (1 <= e_count <= 512):
        raise ValueError("e_count must be in [1..512]")
    if addr_index in RESERVED_RECIPE_BASES or not (0 <= addr_index <= 7):
        raise ValueError("addr_index invalid or collides with reserved [5..7]")
    if (table_off & 63) != 0 or table_off < 0:
        raise ValueError("table_off must be 64B aligned")
    if not (0 <= m_cap <= 0xFFF) or not (0 <= sob_slot <= 127) or not (0 <= sob_inc_per_job <= 31):
        raise ValueError("MOE_DISPATCH word2 field out of bounds")
    if not (0 <= pred_slot_base <= 63) or (pred_slot_base * 256 + 64 + e_count * 2 > MAX_PRED_LINES * 256):
        raise ValueError("MOE_DISPATCH pred table overflows DCCM pred_cache")
    w0 = (
        13
        | ((1 if yield_bit else 0) << 4)
        | ((mode & 0x3) << 5)
        | (((num_tiers - 1) & 0x7) << 7)
        | ((cpu_index & 0xFF) << 10)
        | (((e_count - 1) & 0x1FF) << 18)
        | ((addr_index & 0x7) << 27)
        | ((1 if entry_size_256 else 0) << 30)
        | ((1 if has_sob_inc else 0) << 31)
    )
    w2 = (
        (m_cap & 0xFFF)
        | ((sob_slot & 0x7F) << 12)
        | ((sob_inc_per_job & 0x1F) << 19)
        | ((pred_slot_base & 0xFF) << 24)
    )
    return struct.pack("<III", w0, table_off, w2)


def ref_hybrid_route_decision(
    *,
    opt_in: bool,
    cap_valid: bool,
    expected_skip_ratio: float,
    active_wait_count: int,
    unique_pred_lines: int,
    min_skip_ratio: float = 0.25,
    max_dense_active_waits: int = 64,
    fence_ids: Tuple[int, ...] = (58, 57),
    recipe_base_idx: int = 4,
) -> str:
    if not opt_in:
        return "stock_qman_default"
    if not cap_valid:
        return "stock_qman_no_cap"
    if any(f in RESERVED_COMPUTE_FENCES for f in fence_ids):
        raise ValueError("fence collision with mme_attention0/1 or C4 lane1")
    if recipe_base_idx in RESERVED_RECIPE_BASES:
        raise ValueError("recipe_base collision with mme_attention0/1 or tpc_nop")
    if unique_pred_lines > MAX_PRED_LINES:
        return "stock_qman_pred_overflow"
    if expected_skip_ratio < min_skip_ratio or active_wait_count > max_dense_active_waits:
        return "stock_qman_dense_guard"
    return "arc_v2_cond_dispatch"


def _make_synthetic_fw(is_eng: bool, hook_vma: int = 0, hook_bytes: bytes = b"") -> bytes:
    uuid = ENG_FW_UUID if is_eng else SCHED_FW_UUID
    dccm_sz = ENG_DCCM_SIZE if is_eng else SCHED_DCCM_SIZE
    hbm_off = HEADER_SIZE + dccm_sz
    hdr = struct.pack(
        "<11I",
        uuid[0],
        uuid[1],
        uuid[2],
        uuid[3],
        ARC_FW_SPECS_VERSION,
        2,
        0,
        ARC_HBM_SIZE,
        hbm_off,
        dccm_sz,
        HEADER_SIZE,
    )
    buf = bytearray(hdr + bytes(dccm_sz + ARC_HBM_SIZE))
    # Place duplicate metadata header copy at HBM + 0x38000 (matches real 1.24.1 images).
    buf[hbm_off + HBM_META_COPY_OFF : hbm_off + HBM_META_COPY_OFF + HEADER_SIZE] = hdr
    if hook_vma and hook_bytes:
        pos = hbm_off + (hook_vma - HBM_VMA_BASE)
        buf[pos : pos + len(hook_bytes)] = hook_bytes
    return bytes(buf)


def run_self_test() -> int:
    def expect_raises(label: str, fn) -> None:
        try:
            fn()
        except (FwIsolationError, ValueError):
            return
        raise AssertionError(f"Prove-RED failed: expected exception for {label}")

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        stock = root / "stock"
        iso = root / "iso"
        stock.mkdir()
        for fn in REQUIRED_GAUDI2_BINS:
            is_eng = fn.startswith("eng_")
            if fn in TARGETS:
                cfg = TARGETS[fn]
                data = _make_synthetic_fw(is_eng, cfg["hook_vma"], cfg["orig_hook_bytes"])
            else:
                data = _make_synthetic_fw(is_eng)
            (stock / fn).write_bytes(data)

        # 1. Prove-RED: refuse system /opt/habanalabs & in-place & nested dirs.
        expect_raises("write /opt/habanalabs", lambda: validate_safe_out_dir(stock, pathlib.Path("/opt/habanalabs/engines_fw")))
        expect_raises("write /opt/habanalabs/sub", lambda: validate_safe_out_dir(stock, pathlib.Path("/opt/habanalabs/sub")))
        expect_raises("in-place out==in", lambda: validate_safe_out_dir(stock, stock))
        expect_raises("nested out inside in", lambda: validate_safe_out_dir(stock, stock / "nested"))

        # 2. Prove-RED: incomplete directory rejected (prevents SCAL fallback mixing).
        incomplete = root / "incomplete"
        shutil.copytree(stock, incomplete)
        (incomplete / "sched_cmpt_media.bin").unlink()
        expect_raises("missing sched_cmpt_media.bin", lambda: validate_stock_dir(incomplete))

        # 3. Prove-RED: bad hook fingerprint rejected.
        bad_hook = root / "bad_hook"
        shutil.copytree(stock, bad_hook)
        b = bytearray((bad_hook / "eng_tpc_cmpt.bin").read_bytes())
        ho = 0x802C + (0x40005C12 - HBM_VMA_BASE)
        b[ho : ho + 4] = bytes.fromhex("3474b0f4")  # legacy opcode 4 instead of 5
        (bad_hook / "eng_tpc_cmpt.bin").write_bytes(b)
        expect_raises("legacy hook opcode 4", lambda: validate_stock_dir(bad_hook))

        # 4. Prove-RED: non-zero byte inside [0x5FF0..0x6000+tramp) rejected.
        bad_zero = root / "bad_zero"
        shutil.copytree(stock, bad_zero)
        b2 = bytearray((bad_zero / "eng_mme_cmpt.bin").read_bytes())
        b2[0x802C + CAP_HBM_OFF] = 0xFF
        (bad_zero / "eng_mme_cmpt.bin").write_bytes(b2)
        expect_raises("dirty cap slot 0x5FF0", lambda: validate_stock_dir(bad_zero))

        # 5. Prove-RED: wrong specs_version rejected.
        bad_spec = root / "bad_spec"
        shutil.copytree(stock, bad_spec)
        b3 = bytearray((bad_spec / "eng_nic_scale_up.bin").read_bytes())
        struct.pack_into("<I", b3, 0x10, 0x1B)
        (bad_spec / "eng_nic_scale_up.bin").write_bytes(b3)
        expect_raises("specs_version 0x1B", lambda: validate_stock_dir(bad_spec))

        # 6. GREEN: check-only, patch_to_isolated_dir, and verify_isolated_dir.
        rep = validate_stock_dir(stock)
        assert len(rep) == 17
        assert rep["eng_tpc_cmpt.bin"]["free_hbm_bytes_from_5ff0"] == 204816
        assert rep["eng_mme_cmpt.bin"]["free_hbm_bytes_from_5ff0"] == 204816

        mf = patch_to_isolated_dir(stock, iso)
        assert mf["patched_count"] == 2 and mf["copied_stock_count"] == 15
        assert mf["files"]["eng_tpc_cmpt.bin"]["free_hbm_bytes_after_tramp"] == 204816 - 16 - 708
        assert mf["files"]["eng_mme_cmpt.bin"]["free_hbm_bytes_after_tramp"] == 204816 - 16 - 714
        verify_isolated_dir(iso)
        assert sha256_file(stock / "sched_cmpt_media.bin") == sha256_file(iso / "sched_cmpt_media.bin")

        # 7. Prove-RED: tamper detection on isolated dir (flipped byte in CAP magic & sched bin).
        tamper_cap = root / "tamper_cap"
        shutil.copytree(iso, tamper_cap)
        tb = bytearray((tamper_cap / "eng_tpc_cmpt.bin").read_bytes())
        tb[0x802C + CAP_HBM_OFF] ^= 0x01
        (tamper_cap / "eng_tpc_cmpt.bin").write_bytes(tb)
        expect_raises("tampered CAP magic", lambda: verify_isolated_dir(tamper_cap))

        tamper_sched = root / "tamper_sched"
        shutil.copytree(iso, tamper_sched)
        sb = bytearray((tamper_sched / "sched_cmpt_media.bin").read_bytes())
        sb[0x1002C + 0x5000] = 0xAA
        (tamper_sched / "sched_cmpt_media.bin").write_bytes(sb)
        expect_raises("tampered sched_cmpt_media.bin", lambda: verify_isolated_dir(tamper_sched))

        # 7b. GREEN + Prove-RED for v3 (OPCODE 12/13): redirect + extension + manifest.
        iso_v3 = root / "iso_v3"
        mf3 = patch_to_isolated_dir(stock, iso_v3, version=CAP_VERSION_V3)
        assert mf3["cap_version"] == 3 and mf3["cap_flags"] == 0x1F
        assert mf3["patched_count"] == 2 and mf3["copied_stock_count"] == 15
        verify_isolated_dir(iso_v3)
        for fn in ("eng_tpc_cmpt.bin", "eng_mme_cmpt.bin"):
            assert mf3["files"][fn]["free_hbm_bytes_after_tramp"] > 200000

        tamper_v3_redir = root / "tamper_v3_redir"
        shutil.copytree(iso_v3, tamper_v3_redir)
        rb = bytearray((tamper_v3_redir / "eng_tpc_cmpt.bin").read_bytes())
        rb[0x802C + (OP12_13_REDIR_VMA - HBM_VMA_BASE)] ^= 0x01
        (tamper_v3_redir / "eng_tpc_cmpt.bin").write_bytes(rb)
        expect_raises("tampered v3 redirect stub", lambda: verify_isolated_dir(tamper_v3_redir))

        tamper_v3_ext = root / "tamper_v3_ext"
        shutil.copytree(iso_v3, tamper_v3_ext)
        eb = bytearray((tamper_v3_ext / "eng_mme_cmpt.bin").read_bytes())
        eb[0x802C + (OP12_13_EXT_VMA - HBM_VMA_BASE) + 12] ^= 0xFF
        (tamper_v3_ext / "eng_mme_cmpt.bin").write_bytes(eb)
        expect_raises("tampered v3 ext blob", lambda: verify_isolated_dir(tamper_v3_ext))

        bad_zero_v3 = root / "bad_zero_v3"
        shutil.copytree(stock, bad_zero_v3)
        zb = bytearray((bad_zero_v3 / "eng_tpc_cmpt.bin").read_bytes())
        zb[0x802C + (OP12_13_EXT_VMA - HBM_VMA_BASE) + 64] = 0x55
        (bad_zero_v3 / "eng_tpc_cmpt.bin").write_bytes(zb)
        expect_raises("dirty v3 target HBM region", lambda: patch_to_isolated_dir(bad_zero_v3, root / "iso_bad_v3", version=CAP_VERSION_V3))

        # Verify v3 OPCODE 12/13 wire encoders & negative guards.
        lp12 = ref_encode_load_pred_hbm(0, 5, 0, 0x1000, addr_index=4, use_region5=False, reset_sobs=True)
        assert len(lp12) == 8 and (struct.unpack("<I", lp12[:4])[0] & 0xF) == 12
        expect_raises("OP12 unaligned", lambda: ref_encode_load_pred_hbm(0, 1, 0, 128))
        expect_raises("OP12 256MiB wrap", lambda: ref_encode_load_pred_hbm(0, 2, 0, 0x10000000 - 256))
        expect_raises("OP12 reserved rb5", lambda: ref_encode_load_pred_hbm(0, 1, 0, 0, addr_index=5))

        md13 = ref_encode_moe_dispatch(0, 2, 6, 512, 0x2000, 256, 3, 1, addr_index=4, entry_size_256=False)
        assert len(md13) == 12 and (struct.unpack("<I", md13[:4])[0] & 0xF) == 13
        expect_raises("OP13 e_count=513", lambda: ref_encode_moe_dispatch(0, 0, 6, 513, 0, 64, 0, 1))
        expect_raises("OP13 mode=3", lambda: ref_encode_moe_dispatch(0, 3, 6, 128, 0, 64, 0, 1))
        expect_raises("OP13 pred overflow", lambda: ref_encode_moe_dispatch(0, 0, 6, 512, 0, 64, 0, 1, pred_slot_base=60))

    # 8. Wire-format & Hybrid QMAN/ARC policy truth-table checks (RED + GREEN).
    cd = ref_encode_cond_desc(3, 256, 4, 0x1234, 63, 7, 12, yield_bit=True, invert=False, has_sob_inc=True)
    assert len(cd) == 12
    w0, w1, w2 = struct.unpack("<III", cd)
    assert (w0 & 0xF) == 9 and ((w0 >> 4) & 1) == 1 and ((w0 >> 6) & 1) == 1
    assert ((w0 >> 8) & 0xFF) == 3 and ((w0 >> 16) & 0x1FFF) == 256 and ((w0 >> 29) & 0x7) == 4
    assert w1 == 0x1234 and (w2 & 0xFFF) == 63 and ((w2 >> 12) & 0x7F) == 7 and ((w2 >> 19) & 0x1FFF) == 12

    ws = ref_encode_wait_sob_exp(15, 0xFC500000, 12, yield_bit=False, cond_gate=True, invert=True)
    assert len(ws) == 8
    ww0, ww1 = struct.unpack("<II", ws)
    assert (ww0 & 0xF) == 10 and ((ww0 >> 5) & 7) == 7 and ((ww0 >> 8) & 0x7F) == 15 and ((ww0 >> 16) & 0xFFF) == 12
    assert ww1 == 0xFC500000
    expect_raises("WAIT_SOB rejects wrong 0xF4500000 LBU", lambda: ref_encode_wait_sob_exp(0, 0xF4500000))

    lp = ref_encode_load_pred(0, 64, 0, 0, reset_sobs=True)
    assert len(lp) == 8
    expect_raises("LOAD_PRED overflows 2.5MiB code pool", lambda: ref_encode_load_pred(0, 64, 0, GAUDI2_DATA_SRAM_USABLE_2P5M - 256))
    expect_raises("LOAD_PRED unaligned", lambda: ref_encode_load_pred(0, 1, 0, 128))
    expect_raises("LOAD_PRED >64 lines", lambda: ref_encode_load_pred(0, 65, 0, 0))
    expect_raises("WAIT_SOB non-LBU addr", lambda: ref_encode_wait_sob_exp(0, 0x10000000))

    assert ref_hybrid_route_decision(opt_in=False, cap_valid=True, expected_skip_ratio=0.9, active_wait_count=4, unique_pred_lines=2) == "stock_qman_default"
    assert ref_hybrid_route_decision(opt_in=True, cap_valid=False, expected_skip_ratio=0.9, active_wait_count=4, unique_pred_lines=2) == "stock_qman_no_cap"
    assert ref_hybrid_route_decision(opt_in=True, cap_valid=True, expected_skip_ratio=0.0, active_wait_count=512, unique_pred_lines=2) == "stock_qman_dense_guard"
    assert ref_hybrid_route_decision(opt_in=True, cap_valid=True, expected_skip_ratio=0.8, active_wait_count=128, unique_pred_lines=2) == "stock_qman_dense_guard"
    assert ref_hybrid_route_decision(opt_in=True, cap_valid=True, expected_skip_ratio=0.8, active_wait_count=16, unique_pred_lines=65) == "stock_qman_pred_overflow"
    assert ref_hybrid_route_decision(opt_in=True, cap_valid=True, expected_skip_ratio=0.8, active_wait_count=16, unique_pred_lines=4) == "arc_v2_cond_dispatch"
    for bad_f in (59, 60, 61, 62, 63):
        expect_raises(f"fence collision {bad_f}", lambda f=bad_f: ref_hybrid_route_decision(opt_in=True, cap_valid=True, expected_skip_ratio=0.8, active_wait_count=8, unique_pred_lines=1, fence_ids=(f,)))
    for bad_rb in (5, 6, 7):
        expect_raises(f"recipe_base collision {bad_rb}", lambda rb=bad_rb: ref_hybrid_route_decision(opt_in=True, cap_valid=True, expected_skip_ratio=0.8, active_wait_count=8, unique_pred_lines=1, recipe_base_idx=rb))

    print("[PASS] arc_fw_isolate_patch --self-test passed (prove-RED + GREEN + wire-format + policy matrix).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default="/opt/habanalabs/engines_fw", help="Read-only stock firmware directory")
    ap.add_argument("--out-dir", default=None, help="Isolated output directory for HABANA_SCAL_BIN_PATH")
    ap.add_argument("--version", type=int, choices=(2, 3), default=2, help="Patch ABI version: 2 (Level 1) or 3 (OPCODE 12/13)")
    ap.add_argument("--check-only", action="store_true", help="Read-only verify stock directory (zero writes)")
    ap.add_argument("--verify-dir", default=None, help="Verify an existing isolated directory & manifest")
    ap.add_argument("--emit-env-hint", action="store_true", help="Print isolated single-process launch env hint")
    ap.add_argument("--self-test", action="store_true", help="Run pure-host prove-RED/then-GREEN self-test")
    ap.add_argument("--json", action="store_true", help="Print JSON summary report")
    args = ap.parse_args()

    try:
        if args.self_test:
            return run_self_test()
        if args.verify_dir:
            mf = verify_isolated_dir(pathlib.Path(args.verify_dir))
            if args.json:
                print(json.dumps(mf, indent=2, sort_keys=True))
            else:
                print(
                    f"[PASS] Verified isolated dir {args.verify_dir}: "
                    f"cap={mf['cap_magic']} v{mf['cap_version']} flags=0x{mf['cap_flags']:x} "
                    f"patched={mf['patched_count']} copied={mf['copied_stock_count']}"
                )
            return 0
        if args.check_only:
            rep = validate_stock_dir(pathlib.Path(args.in_dir))
            if args.json:
                print(json.dumps(rep, indent=2, sort_keys=True))
            else:
                print(f"[PASS] Stock directory check-only OK ({len(rep)}/17 Gaudi2 images verified):")
                for fn in sorted(TARGETS):
                    e = rep[fn]
                    print(
                        f"  - {fn}: hbm_off=0x{e['hbm_off']:x} hook={e['hook_vma']} "
                        f"opcode={e['hook_orig_hex']} tramp={e['tramp_bytes']}B "
                        f"free_from_5ff0={e['free_hbm_bytes_from_5ff0']}B sha={e['sha256'][:16]}"
                    )
            return 0
        if not args.out_dir:
            ap.error("--out-dir is required unless --check-only, --verify-dir, or --self-test is passed")
        out_path = pathlib.Path(args.out_dir)
        mf = patch_to_isolated_dir(pathlib.Path(args.in_dir), out_path, version=args.version)
        verify_isolated_dir(out_path)
        if args.json:
            print(json.dumps(mf, indent=2, sort_keys=True))
        else:
            print(
                f"[PASS] Wrote & verified isolated ARC V{mf['cap_version']} directory {out_path}: "
                f"patched={mf['patched_count']} copied={mf['copied_stock_count']} "
                f"cap={mf['cap_magic']} v{mf['cap_version']} flags=0x{mf['cap_flags']:x}"
            )
            if args.emit_env_hint:
                print(f"HABANA_VISIBLE_MODULES=0 HABANA_SCAL_BIN_PATH={out_path} <command>")
        return 0
    except FwIsolationError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
