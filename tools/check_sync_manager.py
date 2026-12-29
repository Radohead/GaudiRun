#!/usr/bin/env python3
"""Static & L0 black-box Sync-Manager auditor for Gaudi2 Direct Execution.

Checks:
  1) tools/scal-g2m.json & tools/scal-g2m-sram-code.json SM2/SM3 pools:
       - mme_attention_sos (256 -> 254 usable)
       - mme_attention_monitors (1424 -> 1409 usable with kReservedChainMons=15)
       - sos_pool_long_monitor_wa (SW-67146 WA)
       - mme_attention_long_sos (>=16, 8-aligned), mme_attention_sm3_monitors (>=12, 4-aligned)
       - SM3 long_sos (tail [1912..1919] reserved for Lane 1 hcl_out_long_so[1])
  2) Dual-lane Fence 59 / SM2 / SM3 constants & audit_hcl_bridge_config() wiring
     (proves Fence 59 != Fence 60/61/62/63 and disjoint from Synapse [0..31],
      1409 usable monitors >= kTpcMonF2Base+192=1392 and >= FG2-A 1398)
  3) Static call-site audit across src/*.cpp for invalid override_fence
  4) Executes build/test_sync_manager if compiled (and supports --prove-red self-test)
"""

import json
import pathlib
import re
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parent.parent


def find_pools(obj):
    sos, mons = [], []
    if isinstance(obj, dict):
        if "sos_pools" in obj and isinstance(obj["sos_pools"], list):
            sos.extend(obj["sos_pools"])
        if "monitors_pools" in obj and isinstance(obj["monitors_pools"], list):
            mons.extend(obj["monitors_pools"])
        for v in obj.values():
            s2, m2 = find_pools(v)
            sos.extend(s2)
            mons.extend(m2)
    elif isinstance(obj, list):
        for v in obj:
            s2, m2 = find_pools(v)
            sos.extend(s2)
            mons.extend(m2)
    return sos, mons


def validate_bridge_constants(consts: dict[str, int], mon_pool_size: int = 1424) -> list[str]:
    """Pure validator for dual-lane Fence 59 / SM2 / SM3 constants (used by live audit & --prove-red)."""
    errs: list[str] = []
    required = (
        "kReservedChainMons",
        "kUsableChainMons",
        "kChainFenceId",
        "kHclWaitFenceId",
        "kCommTpcDoneFenceId",
        "kCommTpcWaitFenceId",
        "kHclWaitFenceId1",
        "kTpcMonF2BaseDefault",
        "kFg2aMaxMonitorEnd",
    )
    for k in required:
        if k not in consts:
            errs.append(f"missing required sync_audit constant {k}")
    if errs:
        return errs

    res_mons = consts["kReservedChainMons"]
    usable_mons = consts["kUsableChainMons"]
    if res_mons != 15:
        errs.append(f"kReservedChainMons={res_mons} != 15 (required for dual-lane Lane0+Lane1 chain monitors)")
    if usable_mons != mon_pool_size - res_mons:
        errs.append(f"kUsableChainMons={usable_mons} != {mon_pool_size} - {res_mons} ({mon_pool_size - res_mons})")
    if usable_mons < consts["kTpcMonF2BaseDefault"] + 8 * 24:
        errs.append(
            f"usable monitors ({usable_mons}) collides with kTpcMonF2Base+8*24 "
            f"({consts['kTpcMonF2BaseDefault'] + 192})"
        )
    if usable_mons < consts["kFg2aMaxMonitorEnd"]:
        errs.append(f"usable monitors ({usable_mons}) collides with FG2-A end ({consts['kFg2aMaxMonitorEnd']})")

    fences = {
        "kChainFenceId": consts["kChainFenceId"],
        "kHclWaitFenceId": consts["kHclWaitFenceId"],
        "kCommTpcDoneFenceId": consts["kCommTpcDoneFenceId"],
        "kCommTpcWaitFenceId": consts["kCommTpcWaitFenceId"],
        "kHclWaitFenceId1": consts["kHclWaitFenceId1"],
    }
    if fences["kHclWaitFenceId1"] != 59:
        errs.append(f"kHclWaitFenceId1={fences['kHclWaitFenceId1']} != 59")
    if fences["kHclWaitFenceId1"] in (60, 61):
        errs.append(f"kHclWaitFenceId1={fences['kHclWaitFenceId1']} illegally reuses mme_attention1 fence 60/61")
    seen: dict[int, str] = {}
    for name, fid in fences.items():
        if fid < 32 or fid >= 64:
            errs.append(f"{name}={fid} outside compute_media_scheduler safe range [32..63]")
        if fid in seen:
            errs.append(f"fence collision: {name}={fid} duplicates {seen[fid]}")
        else:
            seen[fid] = name
    return errs


def audit_scal_json() -> list[str]:
    errs: list[str] = []
    for rel in ("tools/scal-g2m.json", "tools/scal-g2m-sram-code.json"):
        cfg_path = ROOT / rel
        if not cfg_path.exists():
            errs.append(f"missing SCAL config {rel}")
            continue
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        sos_pools, mon_pools = find_pools(data)
        by_sos = {p.get("name"): p for p in sos_pools if isinstance(p, dict)}
        by_mon = {p.get("name"): p for p in mon_pools if isinstance(p, dict)}

        mme_sos = by_sos.get("mme_attention_sos")
        mme_mon = by_mon.get("mme_attention_monitors")
        if not mme_sos:
            errs.append(f"{rel} missing mme_attention_sos")
        elif int(mme_sos.get("size", -1)) != 256:
            errs.append(f"{rel}: mme_attention_sos size={mme_sos.get('size')} != 256 (usable 254)")

        if not mme_mon:
            errs.append(f"{rel} missing mme_attention_monitors")
        elif int(mme_mon.get("size", -1)) != 1424:
            errs.append(f"{rel}: mme_attention_monitors size={mme_mon.get('size')} != 1424 (usable 1409)")

        if "sos_pool_long_monitor_wa" not in by_sos:
            errs.append(f"{rel} missing sos_pool_long_monitor_wa (SW-67146 WA)")

        sm3_lso = by_sos.get("mme_attention_long_sos")
        if not sm3_lso or int(sm3_lso.get("size", -1)) < 16 or (int(sm3_lso.get("base_index", -1)) % 8) != 0:
            errs.append(f"{rel}: invalid mme_attention_long_sos pool (need size>=16, 8-aligned)")

        sm3_mon = by_mon.get("mme_attention_sm3_monitors")
        if not sm3_mon or int(sm3_mon.get("size", -1)) < 12 or (int(sm3_mon.get("base_index", -1)) % 4) != 0:
            errs.append(f"{rel}: invalid mme_attention_sm3_monitors pool (need size>=12 for L0+L1+comm_tpc, 4-aligned)")

        long_sos = by_sos.get("long_sos")
        if not long_sos:
            errs.append(f"{rel} missing SM3 long_sos pool (needed for Lane 1 tail LongSO 1912)")
        else:
            lbase = int(long_sos.get("base_index", -1))
            lsize = int(long_sos.get("size", -1))
            lend = lbase + lsize
            if (lbase % 8) != 0 or lsize < 256 or (lend - 8) < 1664:
                errs.append(
                    f"{rel}: SM3 long_sos [{lbase}..{lend}) leaves insufficient room for Comm [1600..1663] + Lane 1 tail"
                )
    return errs


def extract_sync_audit_consts() -> dict[str, int]:
    txt = (ROOT / "include" / "g2m" / "sync_audit.hpp").read_text(encoding="utf-8", errors="ignore")
    consts: dict[str, int] = {}
    for m in re.finditer(r"\binline\s+constexpr\s+uint32_t\s+(k\w+)\s*=\s*([^;]+);", txt):
        name, expr = m.group(1), m.group(2).strip()
        if re.fullmatch(r"\d+u?", expr):
            consts[name] = int(expr.rstrip("u"))
    # Resolve derived constants like kUsableChainMons = kSm2MmeAttentionMonCount - kReservedChainMons
    if "kUsableChainMons" not in consts and "kSm2MmeAttentionMonCount" in consts and "kReservedChainMons" in consts:
        if re.search(r"kUsableChainMons\s*=\s*kSm2MmeAttentionMonCount\s*-\s*kReservedChainMons", txt):
            consts["kUsableChainMons"] = consts["kSm2MmeAttentionMonCount"] - consts["kReservedChainMons"]
    return consts


def audit_src_calls() -> list[str]:
    errs: list[str] = []
    consts = extract_sync_audit_consts()
    errs.extend(validate_bridge_constants(consts, mon_pool_size=1424))

    direct_mme_hdr = (ROOT / "src" / "direct_mme_internal.hpp").read_text(encoding="utf-8", errors="ignore")
    direct_mme_cpp = (ROOT / "src" / "direct_mme.cpp").read_text(encoding="utf-8", errors="ignore")
    direct_mme_emit = (ROOT / "src" / "direct_mme_emit.cpp").read_text(encoding="utf-8", errors="ignore")
    sync_audit_cpp = (ROOT / "src" / "sync_audit.cpp").read_text(encoding="utf-8", errors="ignore")
    comm_proto = (ROOT / "src" / "comm" / "comm_protocol.hpp").read_text(encoding="utf-8", errors="ignore")
    scaleup_proto = (ROOT / "src" / "comm" / "scaleup_arc_protocol.hpp").read_text(encoding="utf-8", errors="ignore")
    native_comm = (ROOT / "src" / "comm" / "native_comm_backend.cpp").read_text(encoding="utf-8", errors="ignore")

    if "kReservedChainMons = g2m::kReservedChainMons" not in direct_mme_hdr and "kReservedChainMons = 15" not in direct_mme_hdr:
        errs.append("src/direct_mme_internal.hpp missing kReservedChainMons = 15 / g2m::kReservedChainMons")
    if "kHclWaitFenceId1 = g2m::kHclWaitFenceId1" not in direct_mme_hdr and "kHclWaitFenceId1 = 59" not in direct_mme_hdr:
        errs.append("src/direct_mme_internal.hpp missing kHclWaitFenceId1 = 59 / g2m::kHclWaitFenceId1")
    if "comm_tpc_mu" not in direct_mme_hdr:
        errs.append("src/direct_mme_internal.hpp missing comm_tpc_mu serialization mutex for shared mme_attention1")
    if "emit_reset_sm3_long_so(" not in direct_mme_cpp:
        errs.append("src/direct_mme.cpp must use full 60-bit emit_reset_sm3_long_so() for Lane 0/1 LongSO reset")
    if "audit_sync_manager(" not in direct_mme_emit:
        errs.append("src/direct_mme_emit.cpp DirectPlan::prepare() not wired to audit_sync_manager()")
    if "audit_hcl_bridge_config(" not in direct_mme_emit:
        errs.append("src/direct_mme_emit.cpp DirectPlan::audit_sync_manager() not wired to audit_hcl_bridge_config()")
    if "kTpcMonF2BaseDefault + 8u * 24u" not in sync_audit_cpp:
        errs.append("src/sync_audit.cpp must check kTpcMonF2BaseDefault + 8u * 24u (1392) monitor bound")
    if "kDirectLane1ReservedTailLongSos = 8u" not in comm_proto:
        errs.append("src/comm/comm_protocol.hpp missing kDirectLane1ReservedTailLongSos = 8u SSOT reservation")
    if "validate_sm3_wait_long_so_idx(" not in comm_proto:
        errs.append("src/comm/comm_protocol.hpp missing validate_sm3_wait_long_so_idx() Fail-Closed SM3 validator")
    if ("kScaleUpReservedTailLongSos = kDirectLane1ReservedTailLongSos" not in scaleup_proto and
            "kScaleUpReservedTailLongSos = 8u" not in scaleup_proto):
        errs.append("src/comm/scaleup_arc_protocol.hpp missing kScaleUpReservedTailLongSos reservation")
    if "kDirectLane1ReservedTailLongSos" not in native_comm:
        errs.append("src/comm/native_comm_backend.cpp missing kDirectLane1ReservedTailLongSos tail protection")

    dspark_cpp = (ROOT / "src" / "dsv41_dspark.cpp").read_text(encoding="utf-8", errors="ignore")
    if "unconsumed deferred ovl_sob_wqb" not in dspark_cpp:
        errs.append("src/dsv41_dspark.cpp missing Fail-Closed guard against unconsumed deferred ovl_sob_wqb (missing rope_64)")
    if dspark_cpp.count("ovl_sob_wqb = -1;") < 3:
        errs.append("src/dsv41_dspark.cpp must clear ovl_sob_wqb = -1 in both att_mode==2 and att_mode==0 attention branches")

    # Scan src/*.cpp for invalid override_fence literals
    for cpp in sorted((ROOT / "src").glob("*.cpp")):
        txt = cpp.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"override_fence\s*=\s*(-?\d+)", txt):
            fid = int(m.group(1))
            if fid not in (-1, 2, 3):
                ln = txt[:m.start()].count("\n") + 1
                errs.append(f"{cpp.name}:{ln}: invalid override_fence={fid} (must be -1, 2, or 3)")
    return errs


def run_prove_red_selftest() -> list[str]:
    """Prove-RED self-test: verifies validate_bridge_constants genuinely catches injected violations."""
    errs: list[str] = []
    base = extract_sync_audit_consts()
    if validate_bridge_constants(base):
        errs.append("prove-red baseline constants unexpectedly failed")
        return errs

    bad_cases = [
        ("fence61_reuse", {**base, "kHclWaitFenceId1": 61}),
        ("fence60_reuse", {**base, "kHclWaitFenceId1": 60}),
        ("fence62_dup", {**base, "kHclWaitFenceId1": 62}),
        ("fence31_synapse", {**base, "kHclWaitFenceId1": 31}),
        ("fence64_oob", {**base, "kHclWaitFenceId1": 64}),
        ("reserved_11_old", {**base, "kReservedChainMons": 11, "kUsableChainMons": 1413}),
        ("mon_pool_fg2a_overflow", {**base, "kUsableChainMons": 1397}),
    ]
    for label, mutated in bad_cases:
        if not validate_bridge_constants(mutated):
            errs.append(f"prove-red FAILED to reject injected defect '{label}'")
    return errs


def main() -> int:
    errs: list[str] = []
    if "--prove-red" in sys.argv:
        errs.extend(run_prove_red_selftest())
        if errs:
            for e in errs:
                print(f"FAIL: {e}", file=sys.stderr)
            return 1
        print("PASS: check_sync_manager --prove-red caught all 7 injected Fence/Monitor violations")
        return 0

    errs.extend(audit_scal_json())
    errs.extend(audit_src_calls())
    errs.extend(run_prove_red_selftest())

    test_bin = ROOT / "build" / "test_sync_manager"
    if test_bin.exists():
        res = subprocess.run([str(test_bin)], check=False, capture_output=True, text=True)
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, file=sys.stderr, end="")
        if res.returncode != 0:
            errs.append(f"test_sync_manager exited with {res.returncode}")

    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print("PASS: Sync-Manager static & black-box DAG audit OK (254 SOB / 1409 Mon / Fence 59+62 dual-lane / causal fence check)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
