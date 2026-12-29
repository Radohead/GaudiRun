#!/usr/bin/env python3
"""Static guard for P0-1 zero-TPC-ABI pos_buf / tree_pos_buf isolation.

Verifies across all src/dsv41_*.cpp:
  1. Every real t1(sc_.pos_buf[, ...]) DirectPlan binding registers kTagPosBuf (120)
     (or pos_buf_tag_for_offset(t0) for wave-offset bindings t1(sc_.pos_buf + ...))
     UNCONDITIONALLY (never gated on pre_db_patch or any other condition).
  2. ZERO t_idx_pt(..., sc_.pos_buf) / t_idx_pt_legacy(sc_.pos_buf) dummy args register
     kTagPosBuf or any wave-offset tag in [120..247].
  3. ZERO writes of kGenTreePosMagic / kMultiTreePosMagic / 0x54524545 / 0x54524546
     target sc_.pos_buf (must target tree_pos_buf / pos_mtree_pad uploaded to active_pos_buf).
  4. ZERO references to removed pack_linear_pos_buf_cleared or kPosBufLinearClearInts
     in include/ src/ tools/.
  5. --self-test feeds synthetic broken snippets covering ALL failure classes and proves
     RED before checking the real repository.
"""

from __future__ import annotations

import pathlib
import re
import sys
from typing import List, Tuple

TARGET_FILES = (
    "src/dsv41_dspark.cpp",
    "src/dsv41_dspark_plans_c1_wide.cpp",
    "src/dsv41_engine.cpp",
    "src/dsv41_hybrid_plans.cpp",
)

POS_TAG_RE = re.compile(r"\bkTagPosBuf\b|\bpos_buf_tag_for_offset\s*\(|\bpos_tag_\w+\b")
TIDX_RE = re.compile(r"\bt_idx_pt(?:_legacy)?\s*\([^;]*sc_\.pos_buf")
REAL_T1_RE = re.compile(r"\bt1\s*\(\s*sc_\.pos_buf(?:\s*\+[^,]*)?,")
MAGIC_RE = re.compile(r"0x5452454[56]|kGenTreePosMagic|kMultiTreePosMagic")
DEAD_HELPER_RE = re.compile(r"\bpack_linear_pos_buf_cleared\b|\bkPosBufLinearClearInts\b")
LEGACY_DP_SEG_PATCH_RE = re.compile(
    r"\.\s*patch_(?:addr|srf)\s*\(\s*(?:(?:2\s*\*\s*)?seg_cap\b|seg_cap\s*\+)"
)
SHARED_DP_SEG_REF_RE = re.compile(r"\bidx_mme_dp_seg_\s*\[")
SHARED_DP_CAND_REF_RE = re.compile(r"\bdp_idx_cand_mme_t[48]_\b")


def strip_comments(line: str) -> str:
    idx = line.find("//")
    return line[:idx] if idx >= 0 else line


def find_enclosing_tensor_var_and_pos(lines: List[str], hit_idx: int) -> Tuple[str, int, int]:
    """Return (tensor_array_name, tensor_index, block_start_line) for a tensor initializer element."""
    # Check ternary helper assignment (t_pos_m0 / t_pos_mw)
    for k in range(hit_idx, max(-1, hit_idx - 4), -1):
        m = re.search(r"\bDirectTpcTensor\s+(t_pos_\w+)\s*=", lines[k])
        if m:
            return m.group(1), -1, k
    # Scan backwards for DirectTpcTensor <name>[N] = {
    arr_name = ""
    arr_start = -1
    for k in range(hit_idx, max(-1, hit_idx - 16), -1):
        m = re.search(r"\bDirectTpcTensor\s+(\w+)\s*\[\s*\d+\s*\]\s*=", lines[k])
        if m:
            arr_name = m.group(1)
            arr_start = k
            break
    if not arr_name:
        return "", -1, hit_idx
    # Count top-level commas between `{` and `hit_idx`
    joined = "\n".join(lines[arr_start : hit_idx + 1])
    brace = joined.find("{")
    if brace < 0:
        return arr_name, -1, arr_start
    sub = joined[brace + 1 :]
    depth = 0
    idx = 0
    # Stop just before the line containing hit_idx
    prefix = "\n".join(lines[arr_start:hit_idx])
    p_brace = prefix.find("{")
    if p_brace >= 0:
        for ch in prefix[p_brace + 1 :]:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                idx += 1
    else:
        idx = 0
    return arr_name, idx, arr_start


def extract_tag_array_for_call(lines: List[str], arr_name: str, arr_start: int, hit_idx: int) -> Tuple[List[str], str, int]:
    """Find the tag array passed to the add_tpc* call that consumes arr_name."""
    # Find the add_tpc* call referencing arr_name within 25 lines after hit_idx
    call_start = -1
    call_end = -1
    call_re = re.compile(r"\badd_tpc(?:_into|_grid)?\s*\([^;]*\b" + re.escape(arr_name) + r"\b")
    window_hi = min(len(lines), hit_idx + 28)
    for k in range(hit_idx, window_hi):
        if "add_tpc" in lines[k]:
            # Collect statement up to ';'
            stmt_parts = []
            for j in range(k, min(len(lines), k + 8)):
                stmt_parts.append(strip_comments(lines[j]))
                if ";" in stmt_parts[-1]:
                    call_start = k
                    call_end = j
                    break
            stmt = " ".join(stmt_parts)
            if call_re.search(stmt):
                # Find any tt_* array referenced in this statement
                for cand in re.findall(r"\b(tt\w*)\b", stmt):
                    # Look backwards for `const int <cand>[N] = { ... };` (allow multiline)
                    for b in range(call_start, max(-1, arr_start - 4), -1):
                        if re.search(r"\b(?:const\s+)?int\s+" + re.escape(cand) + r"\s*\[\s*\d+\s*\]\s*=", lines[b]):
                            decl = " ".join(strip_comments(lines[m]) for m in range(b, min(len(lines), b + 8)))
                            dm = re.search(
                                r"\b(?:const\s+)?int\s+" + re.escape(cand) + r"\s*\[\s*\d+\s*\]\s*=\s*\{([^}]*)\}",
                                decl,
                            )
                            if dm:
                                elems = [e.strip() for e in dm.group(1).split(",") if e.strip()]
                                return elems, stmt, b
                return [], stmt, call_start
    return [], "", -1


def engine_verify_start_line(lines: List[str]) -> int:
    for i, l in enumerate(lines):
        if "Dsv41Engine::ensure_dp_shared_idx_plans" in l:
            return i
    return 0


def check_text(rel_path: str, text: str) -> Tuple[List[str], int, int]:
    """Check one source file text. Returns (errors, real_t1_ok, tidx_count)."""
    lines = text.splitlines()
    errors: List[str] = []
    real_t1_ok = 0
    tidx_count = 0
    min_line = engine_verify_start_line(lines) if rel_path == "src/dsv41_engine.cpp" else 0

    for i, raw in enumerate(lines):
        line = strip_comments(raw)
        if not line.strip():
            continue

        if DEAD_HELPER_RE.search(line):
            errors.append(f"{rel_path}:{i+1}: forbidden legacy helper reference: {line.strip()}")

        if MAGIC_RE.search(line) and "sc_.pos_buf" in line:
            errors.append(f"{rel_path}:{i+1}: tree magic references sc_.pos_buf: {line.strip()}")

        # Check t_idx_pt / t_idx_pt_legacy mistag
        if TIDX_RE.search(line):
            if i >= min_line:
                tidx_count += 1
            arr_name, elem_idx, arr_start = find_enclosing_tensor_var_and_pos(lines, i)
            if arr_name and elem_idx >= 0:
                tags, _, _ = extract_tag_array_for_call(lines, arr_name, arr_start, i)
                if elem_idx < len(tags) and POS_TAG_RE.search(tags[elem_idx]):
                    errors.append(
                        f"{rel_path}:{i+1}: t_idx_pt dummy arg mistagged with pos_buf tag ({tags[elem_idx]})"
                    )
            continue

        # Check real t1(sc_.pos_buf...) bindings in TARGET_FILES (verify plans in dsv41_engine.cpp)
        if rel_path in TARGET_FILES and i >= min_line and REAL_T1_RE.search(line):
            arr_name, elem_idx, arr_start = find_enclosing_tensor_var_and_pos(lines, i)
            if not arr_name:
                errors.append(f"{rel_path}:{i+1}: could not resolve enclosing tensor for t1(sc_.pos_buf)")
                continue

            # Helper variable t_pos_m0 / t_pos_mw: check the paired pos_tag_* variable and every consumer
            if arr_name.startswith("t_pos_"):
                tag_var = arr_name.replace("t_pos_", "pos_tag_")
                # Look for `const int <tag_var> = ...;` within 4 lines
                found_var = False
                for j in range(i, min(len(lines), i + 5)):
                    if tag_var in lines[j] and "kTagPosBuf" in lines[j]:
                        found_var = True
                        break
                if not found_var:
                    errors.append(f"{rel_path}:{i+1}: {arr_name} missing paired {tag_var} using kTagPosBuf")
                else:
                    real_t1_ok += 1
                continue

            tags, call_stmt, _ = extract_tag_array_for_call(lines, arr_name, arr_start, i)
            if not tags:
                errors.append(f"{rel_path}:{i+1}: t1(sc_.pos_buf) in {arr_name}[{elem_idx}] has NO tag array")
                continue
            if elem_idx < 0 or elem_idx >= len(tags):
                errors.append(
                    f"{rel_path}:{i+1}: t1(sc_.pos_buf) index {elem_idx} out of bounds for tags {tags}"
                )
                continue
            tag_expr = tags[elem_idx]
            if not POS_TAG_RE.search(tag_expr):
                errors.append(
                    f"{rel_path}:{i+1}: t1(sc_.pos_buf) in {arr_name}[{elem_idx}] missing kTagPosBuf (got '{tag_expr}')"
                )
                continue
            # Ensure tag array is NOT gated on pre_db_patch
            if re.search(r"pre_db_patch\s*\?\s*(?:std::span<const int>\()?tt", call_stmt):
                errors.append(
                    f"{rel_path}:{i+1}: kTagPosBuf tag array is gated on pre_db_patch: {call_stmt.strip()}"
                )
                continue
            real_t1_ok += 1

    # Also check direct PDMA/write targeting sc_.pos_buf right after magic assignment in the same block
    for i, raw in enumerate(lines):
        line = strip_comments(raw)
        if re.search(r"pos_mtree_pad\s*\[\s*64\s*\]\s*=\s*(?:SpecTreeTopology::)?kMultiTreePosMagic", line):
            # Ensure the nearest PdmaH2D upload using pos_src does NOT hardcode sc_.pos_buf
            for j in range(i, min(len(lines), i + 25)):
                sj = strip_comments(lines[j])
                if re.search(r"\{\s*pos_src\s*,\s*sc_\.pos_buf\s*,", sj):
                    errors.append(f"{rel_path}:{j+1}: magic-bearing pos_src uploaded to sc_.pos_buf: {sj.strip()}")
                    break

    # P0-10 guard: forbid legacy relative seg_cap patching on shared idx_mme_dp_seg_ and
    # require unified patch_dp_mme_seg_plan / patch_dp_cand_mme_plan (or patch_plan_pos_buf)
    # whenever a caller (e.g. src/dsv41_hybrid_plans.cpp) runs shared dp_mme_idx plans.
    if rel_path == "src/dsv41_hybrid_plans.cpp":
        uses_shared_seg = False
        uses_shared_cand = False
        for i, raw in enumerate(lines):
            line = strip_comments(raw)
            if LEGACY_DP_SEG_PATCH_RE.search(line):
                errors.append(
                    f"{rel_path}:{i+1}: forbidden legacy relative seg_cap tag patch on shared idx_mme_dp_seg_: {line.strip()}"
                )
            if SHARED_DP_SEG_REF_RE.search(line) and "!= nullptr" not in line and "== nullptr" not in line:
                uses_shared_seg = True
            if SHARED_DP_CAND_REF_RE.search(line) and "!= nullptr" not in line and "== nullptr" not in line:
                uses_shared_cand = True
        full_no_comments = "\n".join(strip_comments(l) for l in lines)
        if uses_shared_seg and "patch_dp_mme_seg_plan(" not in full_no_comments:
            errors.append(
                f"{rel_path}: executes shared idx_mme_dp_seg_ without unified patch_dp_mme_seg_plan() (missing kTagPosBuf & Route 1C)"
            )
        if uses_shared_cand and "patch_dp_cand_mme_plan(" not in full_no_comments:
            errors.append(
                f"{rel_path}: executes shared dp_idx_cand_mme_* without unified patch_dp_cand_mme_plan() (missing kTagPosBuf)"
            )

    return errors, real_t1_ok, tidx_count


def run_self_test() -> int:
    cases = [
        (
            "missing_tag",
            "src/dsv41_dspark.cpp",
            """
            DirectTpcTensor t_ir[5] = {
                t3(s_O, DType::BF16, 512, 16, 6),
                rope_tensor(c, rope_, 0u),
                rope_tensor(s, rope_),
                t1(sc_.pos_buf, DType::I32, UPOS),
                t3(out, DType::BF16, 4096, 6, 2),
            };
            sob.add_tpc(pl, k_.o_invrope_tr, t_ir, {}, 96);
            """,
            "has NO tag array",
        ),
        (
            "pre_db_patch_gated",
            "src/dsv41_dspark.cpp",
            """
            DirectTpcTensor t_sm[5] = {
                t3(s_S, DType::F32, 256, 16, 6),
                t1(sink, DType::F32, 16),
                t2(ci, DType::I32, 512, 6),
                t1(sc_.pos_buf, DType::I32, UPOS),
                t3(s_P, DType::BF16, 256, 16, 6),
            };
            const int tt_sm[5] = {-1, pt(16), -1, kTagPosBuf, -1};
            sob.add_tpc(pl, k_.mme_attn_softmax, t_sm, s_sm, 96, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_sm) : std::span<const int>{});
            """,
            "gated on pre_db_patch",
        ),
        (
            "t_idx_pt_mistag",
            "src/dsv41_engine.cpp",
            """
            DirectTpcTensor tu[5] = {
                t_idx_data_quad(kv_, 3, 0, 1u),
                t_idx_sc_quad(kv_, 3, 0, 1u),
                t2(s_k, DType::BF16, 128, 8192u),
                t1(sc_.pos_buf, DType::I32, dp_pos_dim),
                t_idx_pt(kv_, 3, sc_.pos_buf),
            };
            const int ttu[5] = {-1, -1, -1, kTagPosBuf, kTagPosBuf};
            sob.add_tpc_into(pl, k_.idx_unpack_page_sram, tu, su, 24u, -1, 0u, s0, 24, ttu, stu);
            """,
            "t_idx_pt dummy arg mistagged",
        ),
        (
            "magic_to_pos_buf",
            "src/dsv41_dspark_batch.cpp",
            """
            pos_mtree_pad[64] = SpecTreeTopology::kMultiTreePosMagic;
            DirectRuntime::PdmaH2D h2ds[1] = {
                {pos_src, sc_.pos_buf, pos_bytes},
            };
            """,
            "magic-bearing pos_src uploaded to sc_.pos_buf",
        ),
        (
            "legacy_clear_helper",
            "src/dsv41_dspark_batch.cpp",
            """
            const int n = g2m::pack_linear_pos_buf_cleared(pos_flat, T_ver, buf, 256);
            """,
            "forbidden legacy helper",
        ),
        (
            "hybrid_legacy_seg_patch",
            "src/dsv41_hybrid_plans.cpp",
            """
            auto& spl = *idx_mme_dp_seg_[dp_k_idx][0];
            if (kv_.paged_idx) spl.patch_addr(seg_cap, kv_.idx_pool.pt_dev_addr(kv_owner));
            spl.patch_srf(2 * seg_cap, (uint32_t(k_ver) << 8) | uint32_t(ratio));
            spl.run();
            """,
            "forbidden legacy relative seg_cap tag patch",
        ),
        (
            "hybrid_cand_missing_posbuf",
            "src/dsv41_hybrid_plans.cpp",
            """
            auto& cpl = *dp_idx_cand_mme_t8_[0];
            cpl.patch_srf(0, uint32_t(t0_c) << 8);
            cpl.run();
            """,
            "without unified patch_dp_cand_mme_plan()",
        ),
    ]

    all_ok = True
    for name, rel, snippet, expect in cases:
        errs, _, _ = check_text(rel, snippet)
        hit = any(expect in e for e in errs)
        print(f"[self-test] {name:20s}: {'PASS (RED caught)' if hit else 'FAIL (missed!)'} | errs={errs}")
        if not hit:
            all_ok = False
    return 0 if all_ok else 1


def main() -> int:
    if "--self-test" in sys.argv[1:]:
        return run_self_test()

    root = pathlib.Path(__file__).resolve().parent.parent
    all_errors: List[str] = []
    per_file_real = {}
    per_file_tidx = {}

    for p in sorted((root / "src").glob("dsv41_*.cpp")):
        rel = p.relative_to(root).as_posix()
        txt = p.read_text(encoding="utf-8", errors="replace")
        errs, n_real, n_tidx = check_text(rel, txt)
        all_errors.extend(errs)
        if rel in TARGET_FILES:
            per_file_real[rel] = n_real
            per_file_tidx[rel] = n_tidx

    # Also verify no dead helper references in include/ and tools/ (excluding this script)
    for d in ("include", "tools"):
        for p in sorted((root / d).rglob("*")):
            if p.suffix not in (".hpp", ".h", ".cpp", ".cc", ".py"):
                continue
            if p.resolve() == pathlib.Path(__file__).resolve():
                continue
            rel = p.relative_to(root).as_posix()
            for i, raw in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines()):
                if DEAD_HELPER_RE.search(strip_comments(raw)):
                    all_errors.append(f"{rel}:{i+1}: forbidden legacy helper reference: {raw.strip()}")

    total_real = sum(per_file_real.values())
    total_tidx = sum(per_file_tidx.values())
    print("pos_buf isolation audit:")
    for rel in TARGET_FILES:
        print(f"  {rel}: real_t1_tagged={per_file_real.get(rel, 0)}, t_idx_pt_excluded={per_file_tidx.get(rel, 0)}")
    print(f"  TOTAL: real_t1_tagged={total_real}, t_idx_pt_excluded={total_tidx}, errors={len(all_errors)}")

    if all_errors:
        for e in all_errors:
            print(f"ERROR: {e}")
        return 1
    if total_real != 101:
        print(f"WARNING: expected 101 real tagged sites, got {total_real}")
    if total_tidx != 17:
        print(f"WARNING: expected 17 t_idx_pt sites in target files, got {total_tidx}")
    print("GREEN: all P0-1 pos_buf isolation invariants satisfied.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
