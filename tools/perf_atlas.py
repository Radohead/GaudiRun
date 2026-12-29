#!/usr/bin/env python3
"""g2m-perf-atlas -- zero-dependency performance ledger, law library and explorer.

Pure Python 3 standard library. Reads and writes only JSON/JSONL under
docs/perf_atlas/ plus read-only scans of tools/, src/ and tpc/kernels/.

Subcommands
-----------
scan-mme   Static anti-pattern scanner over tools/*mme_manifest*.json and src/.
scan-tpc   Static anti-pattern scanner over tpc/kernels/*.c and the VLM spill baseline.
diagnose   Bucket any 50 MHz DEVICE_TICK capture (raw CSV, nested summary JSON, or
           flat single-trace JSON) into the 5 time buckets, then emit Top-5 law-linked
           recommendations and anti-pattern red cards.
record     Validate one measured node and append it to docs/perf_atlas/events.jsonl,
           then recompute catch_count in docs/perf_atlas/tools_scorecard.json.
report     Print the full Markdown dashboard built from docs/perf_atlas/*.

Conventions
-----------
* All measurements in the ledger are MEASURED values copied from the empirical reports;
  the tool never invents numbers.
* Every subcommand accepts --json (machine-readable output) and --out <path>.
* Encoding is UTF-8 without BOM, line endings are LF.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import pathlib
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
ATLAS_DIR = ROOT / "docs" / "perf_atlas"
EVENTS_PATH = ATLAS_DIR / "events.jsonl"
PATTERNS_PATH = ATLAS_DIR / "patterns.json"
SCORECARD_PATH = ATLAS_DIR / "tools_scorecard.json"

REGIMES = ("R1", "R2", "R3-Decode", "R3-Prefill", "R4", "ALL")
BUCKETS = (
    "T_device_local",
    "T_comm_exposed",
    "T_host_sync",
    "T_serving_io",
    "T_resource_wall",
)
MODELS = ("dsv41", "mistral5", "multi")
VERDICTS = ("KEEP", "REVERTED", "KILLED", "INFRA")

REQUIRED_EVENT_FIELDS = (
    "id",
    "date",
    "model",
    "wave",
    "commit_or_tag",
    "verdict",
    "regime",
    "bucket",
    "change",
    "metric_before",
    "metric_after",
    "delta_summary",
    "root_cause",
    "laws_or_antipatterns",
    "caught_by_tool",
    "evidence",
    "provenance",
)

# Physical constants of the dual-MME 4w1h shape and the 128B cacheline rule.
MME_DUAL_WAVE_COLS = 1024
MME_TILE_COLS = 512
CACHELINE_BYTES = 128
def _load_code_pool_hard_cap_mib() -> float:
    caps_path = pathlib.Path(__file__).resolve().parent.parent / "docs" / "perf_atlas" / "topology_caps.json"
    if caps_path.is_file():
        try:
            data = json.loads(caps_path.read_text(encoding="utf-8"))
            v = data.get("topologies", {}).get("track_c_4c", {}).get("code_pool_hard_mib")
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
        except Exception:
            pass
    return 75.0


CODE_POOL_HARD_CAP_MIB = _load_code_pool_hard_cap_mib()

DTYPE_BYTES = {
    "BF16": 2,
    "BF16_U16": 2,
    "FP16": 2,
    "F16": 2,
    "F32": 4,
    "FP32": 4,
    "FLOAT32": 4,
    "F8": 1,
    "FP8": 1,
    "F8_143": 1,
    "F8_152": 1,
    "FP8_143": 1,
    "FP8_152": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "F4": 0.5,
    "MXFP4": 0.5,
}

# Hand-tuned kernels that must never be "simplified" by a generic codegen pass.
# (dsv41_dsa_* / dsv41_mla_* are kept in the list even when no kernel currently matches,
#  so that the protection list stays aligned with the pattern library.)
PROTECTED_KERNEL_PREFIXES = (
    "dsv41_dsa_",
    "dsv41_csa2_",
    "dsv41_mla_",
    "m5_gdp_recur_multi_f32",
    "m5_gdp_wy_",
    "m5_moe_deq_sram",
    "m5_idx_topk2048_dec_vpu_",
)
PROTECTED_KERNEL_MXFP4_RE = re.compile(r"mxfp4", re.IGNORECASE)

GLUE_KERNEL_RE = re.compile(
    r"(quant|deq|rescale|transpose|to_f8|to_h8|bf16_add|pack|copy)", re.IGNORECASE
)
SCALAR_LD_G_RE = re.compile(r"\bs_[A-Za-z0-9_]*_ld_g\b")
SCALAR_ST_G_RE = re.compile(r"\bs_[A-Za-z0-9_]*_st_g\b")
LOOP_HEADER_RE = re.compile(r"\b(for|while)\s*\(")
COMM_OP_RE = re.compile(r"(comm|hccl|allreduce|all_reduce|barrier|sync|reduce|reduce_scatter|\bag\b|\bar\b)", re.IGNORECASE)

TRACE_HINT_KEYS = (
    "span_ms",
    "mme_ms",
    "tpc_ms",
    "host_ms",
    "active_ms",
    "ops_union_ms",
    "has_core_metrics",
    "tpc_avg_cores",
    "mme_avg_cores",
    "ops_alone_ms",
    "ops_avg_cores",
    "gap_stats",
)

# ---------------------------------------------------------------------------
# Generic I/O helpers
# ---------------------------------------------------------------------------


def _read_text(path: pathlib.Path) -> str:
    return pathlib.Path(path).read_text(encoding="utf-8")


def _write_text(path: pathlib.Path, text: str) -> None:
    """Write UTF-8 (no BOM) with LF line endings."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if text and not text.endswith("\n"):
        text += "\n"
    p.write_bytes(text.encode("utf-8"))


def _write_json(path: pathlib.Path, obj: Any) -> None:
    _write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n")


def _load_json(path: pathlib.Path) -> Any:
    return json.loads(_read_text(path))


def _rel(path: pathlib.Path) -> str:
    """Repo-relative POSIX path (never an absolute machine path)."""
    p = pathlib.Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return p.name


def _emit(payload: Any, text: str, as_json: bool, out_path: Optional[str]) -> None:
    body = json.dumps(payload, indent=2, ensure_ascii=False) + "\n" if as_json else text
    if out_path:
        _write_text(pathlib.Path(out_path), body)
    sys.stdout.write(body)


def _now_iso() -> str:
    return datetime.datetime.now().replace(microsecond=0).isoformat()


def _pct(x: float) -> str:
    return "%.1f%%" % (100.0 * x)


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return ("%.4f" % x).rstrip("0").rstrip(".") if x != int(x) else "%d" % int(x)
    return str(x)


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return "_none_\n"
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join([":---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join("" if c is None else str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Atlas data access
# ---------------------------------------------------------------------------


def load_events() -> List[Dict[str, Any]]:
    if not EVENTS_PATH.is_file():
        return []
    events = []
    for lineno, line in enumerate(_read_text(EVENTS_PATH).splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit("[perf_atlas] %s:%d invalid JSON: %s" % (_rel(EVENTS_PATH), lineno, exc))
    return events


def load_patterns() -> Dict[str, Any]:
    if not PATTERNS_PATH.is_file():
        return {"laws": [], "antipatterns": [], "regimes": {}, "buckets": {}}
    return _load_json(PATTERNS_PATH)


def load_scorecard() -> Dict[str, Any]:
    if not SCORECARD_PATH.is_file():
        return {"families": [], "catch_count_total": 0}
    return _load_json(SCORECARD_PATH)


def scorecard_tool_family(scorecard: Dict[str, Any]) -> Dict[str, str]:
    """tool id -> family id."""
    mapping: Dict[str, str] = {}
    for fam in scorecard.get("families", []):
        for tool in fam.get("representative_tools", []):
            mapping[tool] = fam.get("id", "unknown")
    return mapping


def derived_catch_counts(events: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for ev in events:
        for tool in ev.get("caught_by_tool", []) or []:
            counts[tool] = counts.get(tool, 0) + 1
    return counts


def recompute_scorecard(scorecard: Dict[str, Any], events: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Recompute every family catch_count from events.jsonl (single source of truth)."""
    per_tool = derived_catch_counts(events)
    total = 0
    known = set()
    for fam in scorecard.get("families", []):
        fam_total = 0
        tools = fam.get("representative_tools", [])
        for tool in tools:
            known.add(tool)
            fam_total += per_tool.get(tool, 0)
        fam["catch_count"] = fam_total
        total += fam_total
    scorecard["catch_count_total"] = total
    orphans = sorted(t for t in per_tool if t not in known)
    if orphans:
        scorecard["unmapped_tools"] = orphans
    else:
        scorecard.pop("unmapped_tools", None)
    return scorecard


def sync_scorecard(events: Optional[Sequence[Dict[str, Any]]] = None, write: bool = True) -> Dict[str, Any]:
    events = load_events() if events is None else events
    scorecard = load_scorecard()
    recompute_scorecard(scorecard, events)
    if write:
        _write_json(SCORECARD_PATH, scorecard)
    return scorecard


# ---------------------------------------------------------------------------
# scan-mme
# ---------------------------------------------------------------------------


def _elem_bytes(dtype: Optional[str]) -> Optional[float]:
    if not dtype:
        return None
    return DTYPE_BYTES.get(str(dtype).strip().upper())


# Model families reported by the scan-mme `by_model` breakdown. Inferred purely from the
# manifest filename prefix (`dsv41_*` vs `m5_*`); anything else is bucketed as `other`,
# so Mistral 5 and DSV4.1 static MME findings are never conflated.
MME_MANIFEST_MODELS = ("dsv41", "mistral5", "other")


def _manifest_model(manifest_rel: Optional[str]) -> str:
    """Map a manifest path to its model family (`dsv41` / `mistral5` / `other`)."""
    if not manifest_rel:
        return "other"
    base = pathlib.PurePosixPath(str(manifest_rel).replace("\\", "/")).name.lower()
    if base.startswith("dsv41_"):
        return "dsv41"
    if base.startswith("m5_"):
        return "mistral5"
    return "other"


def _load_manifest_specs(patterns: Sequence[str]) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """Return (specs, manifest_rel_paths, warnings)."""
    specs: List[Dict[str, Any]] = []
    files: List[str] = []
    warnings: List[str] = []
    for pat in patterns:
        pat = pat.strip()
        if not pat:
            continue
        hits = sorted(ROOT.glob(pat))
        if not hits and pathlib.Path(pat).exists():
            hits = [pathlib.Path(pat)]
        if not hits:
            warnings.append("no manifest matched: %s" % pat)
            continue
        for path in hits:
            rel = _rel(path)
            try:
                data = _load_json(path)
            except Exception as exc:  # pragma: no cover - malformed manifest
                warnings.append("%s: invalid JSON (%s)" % (rel, exc))
                continue
            if isinstance(data, dict) and isinstance(data.get("specs"), list):
                items = data["specs"]
            elif isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                items = [data]
            else:
                warnings.append("%s: unsupported manifest root type" % rel)
                continue
            files.append(rel)
            for item in items:
                if not isinstance(item, dict):
                    continue
                spec = dict(item)
                spec["_manifest"] = rel
                if "N" not in spec or "K" not in spec:
                    warnings.append("%s: spec %r missing N/K" % (rel, spec.get("name")))
                    continue
                specs.append(spec)
    return specs, files, warnings


def _tiles(n: int) -> int:
    return int((n + MME_TILE_COLS - 1) // MME_TILE_COLS)


def _spec_shape(spec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": spec.get("name"),
        "manifest": spec.get("_manifest"),
        "M": spec.get("M"),
        "K": spec.get("K"),
        "N": spec.get("N"),
        "a": spec.get("a"),
        "b": spec.get("b"),
        "out": spec.get("out"),
        "ta": spec.get("ta"),
        "tb": spec.get("tb"),
    }


def _aggregate_specs(specs: Iterable[Dict[str, Any]], key_fields: Sequence[str]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for spec in specs:
        key = tuple(spec.get(f) for f in key_fields)
        g = groups.get(key)
        if g is None:
            g = {f: spec.get(f) for f in key_fields}
            g["count"] = 0
            g["examples"] = []
            g["manifests"] = []
            groups[key] = g
        g["count"] += 1
        name = spec.get("name")
        if name and name not in g["examples"] and len(g["examples"]) < 4:
            g["examples"].append(name)
        man = spec.get("_manifest")
        if man and man not in g["manifests"]:
            g["manifests"].append(man)
    return list(groups.values())


def scan_mme(
    manifest_patterns: Sequence[str],
    src_dir: str = "src",
    kernels_dir: str = "tpc/kernels",
) -> Dict[str, Any]:
    specs, manifest_files, warnings = _load_manifest_specs(manifest_patterns)

    mme1_idle: List[Dict[str, Any]] = []
    odd_tiles: List[Dict[str, Any]] = []
    partial_last: List[Dict[str, Any]] = []
    non_aligned: List[Dict[str, Any]] = []

    for spec in specs:
        try:
            n = int(spec["N"])
            k = int(spec["K"])
            m = int(spec.get("M", 0) or 0)
        except (TypeError, ValueError):
            warnings.append("spec %r: non-integer M/K/N" % spec.get("name"))
            continue
        t = _tiles(n)
        shape = _spec_shape(spec)

        if n <= MME_TILE_COLS:
            entry = dict(shape)
            entry["tiles"] = t
            entry["detail"] = (
                "N <= %d: only 1 of the 2 MME halves is used (dual-MME 4w1h eats %d cols/wave)"
                % (MME_TILE_COLS, MME_DUAL_WAVE_COLS)
            )
            mme1_idle.append(entry)

        if n > MME_TILE_COLS and t % 2 == 1:
            entry = dict(shape)
            entry["tiles"] = t
            entry["last_tile_cols"] = n - (t - 1) * MME_TILE_COLS
            entry["detail"] = (
                "ceil(N/%d) = %d is ODD: the last dual-MME wave leaves MME1 idle "
                "(balance via trans_b=true, add_mme_pair+OUTER_LOOP, 2w2h, or same-input merge)"
                % (MME_TILE_COLS, t)
            )
            odd_tiles.append(entry)

        if n > MME_TILE_COLS and n % MME_TILE_COLS != 0:
            entry = dict(shape)
            entry["tiles"] = t
            entry["last_tile_cols"] = n % MME_TILE_COLS
            entry["detail"] = "N %% %d = %d: partial last tile wastes %d cols" % (
                MME_TILE_COLS,
                n % MME_TILE_COLS,
                MME_TILE_COLS - (n % MME_TILE_COLS),
            )
            partial_last.append(entry)

        ab = _elem_bytes(spec.get("a"))
        ob = _elem_bytes(spec.get("out"))
        bad: List[str] = []
        if ab is not None and (k * ab) % CACHELINE_BYTES != 0:
            bad.append("K*elem(a) = %d*%sB = %dB" % (k, _fmt(ab), int(k * ab)))
        if ob is not None and (n * ob) % CACHELINE_BYTES != 0:
            bad.append("N*elem(out) = %d*%sB = %dB" % (n, _fmt(ob), int(n * ob)))
        if bad:
            entry = dict(shape)
            entry["violations"] = bad
            entry["detail"] = "; ".join("%s not 128B aligned" % b for b in bad)
            non_aligned.append(entry)

    # --- same-input merge candidates -------------------------------------
    # Group by (M, K, a, b) so only matrices sharing the same left operand and
    # the same right-operand dtype (i.e. the same input tensor) are paired.
    by_input: Dict[Tuple[Any, ...], Dict[int, List[Dict[str, Any]]]] = {}
    for spec in specs:
        try:
            n = int(spec["N"])
        except (TypeError, ValueError):
            continue
        key = (spec.get("M"), spec.get("K"), spec.get("a"), spec.get("b"))
        by_input.setdefault(key, {}).setdefault(n, []).append(spec)

    merge_candidates: List[Dict[str, Any]] = []
    for (m, k, a, b), n_map in by_input.items():
        smalls = sorted(n for n in n_map if n <= MME_TILE_COLS)
        larges = sorted(n for n in n_map if n > MME_TILE_COLS)
        for nl in larges:
            tl = _tiles(nl)
            if tl % 2 == 0 and nl % MME_TILE_COLS == 0:
                continue  # already balanced and exact
            for ns in smalls:
                combined = nl + ns
                tc = _tiles(combined)
                exact = combined % MME_TILE_COLS == 0
                if tc % 2 != 0:
                    continue  # merge would not fix the dual-MME parity
                if tc == tl and not exact:
                    continue  # no tile-count change at all
                merge_candidates.append(
                    {
                        "M": m,
                        "K": k,
                        "a": a,
                        "b": b,
                        "n_large": nl,
                        "n_small": ns,
                        "n_combined": combined,
                        "tiles_before": tl,
                        "tiles_after": tc,
                        "exact_fill": exact,
                        "last_tile_cols": combined % MME_TILE_COLS or MME_TILE_COLS,
                        "large_examples": [s.get("name") for s in n_map[nl][:3]],
                        "small_examples": [s.get("name") for s in n_map[ns][:3]],
                        "large_manifests": sorted({s.get("_manifest") for s in n_map[nl]}),
                        "small_manifests": sorted({s.get("_manifest") for s in n_map[ns]}),
                        "dtype_parity": "same a/b dtype (%s x %s)" % (a, b),
                        "detail": (
                            "%d + %d = %d -> %d x %d-col tiles (even)%s"
                            % (
                                nl,
                                ns,
                                combined,
                                tc,
                                MME_TILE_COLS,
                                "" if exact else ", last tile %d/%d partial"
                                % (combined % MME_TILE_COLS, MME_TILE_COLS),
                            )
                        ),
                    }
                )
    # Collapse per-M repetitions of the same (N_large, N_small) shape pair.
    merged: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for c in merge_candidates:
        key = (c["n_large"], c["n_small"], c["K"], c["a"], c["b"])
        g = merged.get(key)
        if g is None:
            g = dict(c)
            g["large_manifests"] = list(c.get("large_manifests", []))
            g["small_manifests"] = list(c.get("small_manifests", []))
            g["spec_pairs"] = 0
            g["M_values"] = []
            g["examples"] = []
            merged[key] = g
        g["spec_pairs"] += 1
        if c["M"] not in g["M_values"]:
            g["M_values"].append(c["M"])
        for man in c.get("large_manifests", []):
            if man and man not in g["large_manifests"]:
                g["large_manifests"].append(man)
        for man in c.get("small_manifests", []):
            if man and man not in g["small_manifests"]:
                g["small_manifests"].append(man)
        for ex in list(c["large_examples"][:1]) + list(c["small_examples"][:1]):
            if ex and ex not in g["examples"] and len(g["examples"]) < 4:
                g["examples"].append(ex)
    merge_candidates = list(merged.values())
    for g in merge_candidates:
        g["M_values"] = sorted(g["M_values"], key=lambda v: (v is None, v))
        g["large_manifests"] = sorted(set(g["large_manifests"]))
        g["small_manifests"] = sorted(set(g["small_manifests"]))
    # Prefer exact fills, then parity fixes with the fewest extra partial cols.
    merge_candidates.sort(key=lambda c: (not c["exact_fill"], not (c["tiles_before"] % 2 == 1), c["n_combined"]))
    merge_candidates = merge_candidates[:24]

    # --- missing add_mme_pair / with_outer_loop --------------------------
    src_root = ROOT / src_dir
    pair_counts: Dict[str, Dict[str, int]] = {}
    for group, files in (("mistral5", sorted(src_root.glob("mistral5_*.cpp"))),
                         ("dsv41", sorted(src_root.glob("dsv41_*.cpp")))):
        agg = {"add_mme_pair": 0, "with_outer_loop": 0, "files": 0}
        for path in files:
            try:
                txt = _read_text(path)
            except OSError:
                continue
            agg["files"] += 1
            agg["add_mme_pair"] += len(re.findall(r"\badd_mme_pair\b", txt))
            agg["with_outer_loop"] += len(re.findall(r"\bwith_outer_loop\b", txt))
        pair_counts[group] = agg
    src_total_cpp = len(sorted(src_root.glob("*.cpp"))) if src_root.is_dir() else 0

    # --- explicit transpose kernels that MME trans_a/trans_b/ldc could absorb
    kroot = ROOT / kernels_dir
    transpose_kernels = sorted(kroot.glob("*transpose*_gaudi2.c")) if kroot.is_dir() else []
    search_files: List[pathlib.Path] = []
    for base in (src_root, ROOT / "include" / "g2m"):
        if base.is_dir():
            search_files.extend(sorted(base.glob("*.cpp")))
            search_files.extend(sorted(base.glob("*.hpp")))
    transpose_findings: List[Dict[str, Any]] = []
    for kern in transpose_kernels:
        stem = kern.name[: -len(".c")]
        short = re.sub(r"^(dsv41_|m5_)", "", stem)
        short = re.sub(r"_gaudi2$", "", short)
        sym_re = re.compile(r"\b(%s|%s)\b" % (re.escape(stem), re.escape(short)))
        load_re = re.compile(r"\b%s\b" % re.escape(stem))
        refs: List[Dict[str, Any]] = []
        total_refs = 0
        load_sites = 0
        for path in search_files:
            try:
                txt = _read_text(path)
            except OSError:
                continue
            hits = [i for i, line in enumerate(txt.splitlines(), 1) if sym_re.search(line)]
            if hits:
                total_refs += len(hits)
                load_sites += len(load_re.findall(txt))
                refs.append({"file": _rel(path), "lines": hits[:8], "count": len(hits)})
        refs.sort(key=lambda r: -r["count"])
        transpose_findings.append(
            {
                "kernel": stem,
                "kernel_path": _rel(kern),
                "symbol": short,
                "reference_count": total_refs,
                "loader_sites": load_sites,
                "references": refs,
                "detail": (
                    "runtime transpose TPC kernel (%d symbol refs in %d files): check whether MME "
                    "trans_a/trans_b/ldc or a packed-weight layout can absorb it (L4)"
                    % (total_refs, len(refs))
                ),
            }
        )

    mme1_agg = _aggregate_specs(mme1_idle, ("N", "K", "a", "b", "out", "tb"))
    odd_agg = _aggregate_specs(odd_tiles, ("N", "K", "a", "b", "out", "tb"))
    partial_agg = _aggregate_specs(partial_last, ("N", "K", "a", "b", "out", "tb"))
    nonalign_agg = _aggregate_specs(non_aligned, ("K", "N", "a", "out"))

    # --- per-model breakdown (manifest filename prefix dsv41_* vs m5_*) ---
    by_model: Dict[str, Dict[str, Any]] = {
        mk: {
            "manifests": [],
            "specs": 0,
            "MME1_IDLE": 0,
            "ODD_512_TILES": 0,
            "PARTIAL_LAST_TILE": 0,
            "NON_128B_ALIGNED": 0,
            "SHARED_INPUT_MERGE_CANDIDATE": 0,
            "M_values": [],
        }
        for mk in MME_MANIFEST_MODELS
    }
    for spec in specs:
        bm = by_model[_manifest_model(spec.get("_manifest"))]
        bm["specs"] += 1
        man = spec.get("_manifest")
        if man and man not in bm["manifests"]:
            bm["manifests"].append(man)
        mval = spec.get("M")
        if isinstance(mval, int) and not isinstance(mval, bool) and mval not in bm["M_values"]:
            bm["M_values"].append(mval)
    for finding_key, entries in (
        ("MME1_IDLE", mme1_idle),
        ("ODD_512_TILES", odd_tiles),
        ("PARTIAL_LAST_TILE", partial_last),
        ("NON_128B_ALIGNED", non_aligned),
    ):
        for entry in entries:
            by_model[_manifest_model(entry.get("manifest"))][finding_key] += 1
    for cand in merge_candidates:
        models = {
            _manifest_model(m)
            for m in list(cand.get("large_manifests", [])) + list(cand.get("small_manifests", []))
        }
        for mk in models:
            by_model[mk]["SHARED_INPUT_MERGE_CANDIDATE"] += 1
    for bm in by_model.values():
        bm["manifests"] = sorted(bm["manifests"])
        bm["M_values"] = sorted(bm["M_values"])

    payload = {
        "tool": "scan-mme",
        "generated_at": _now_iso(),
        "inputs": {
            "manifests": manifest_files,
            "specs_scanned": len(specs),
            "src_dir": src_dir,
            "kernels_dir": kernels_dir,
            "src_cpp_files": src_total_cpp,
        },
        "warnings": warnings,
        "summary": {
            "specs": len(specs),
            "MME1_IDLE": len(mme1_idle),
            "ODD_512_TILES": len(odd_tiles),
            "PARTIAL_LAST_TILE": len(partial_last),
            "NON_128B_ALIGNED": len(non_aligned),
            "SHARED_INPUT_MERGE_CANDIDATE": len(merge_candidates),
            "add_mme_pair": {k: v["add_mme_pair"] for k, v in pair_counts.items()},
            "with_outer_loop": {k: v["with_outer_loop"] for k, v in pair_counts.items()},
            "EXPLICIT_TRANSPOSE_LDC_CANDIDATE": len(transpose_findings),
            "by_model": by_model,
        },
        "findings": {
            "MME1_IDLE": mme1_agg,
            "ODD_512_TILES": odd_agg,
            "PARTIAL_LAST_TILE": partial_agg,
            "NON_128B_ALIGNED": nonalign_agg,
            "SHARED_INPUT_MERGE_CANDIDATE": merge_candidates,
            "MISSING_MME_PAIR_OUTER_LOOP": {
                "groups": pair_counts,
                "gap": pair_counts.get("mistral5", {}).get("add_mme_pair", 0) == 0,
                "detail": (
                    "src/mistral5_*.cpp has 0 add_mme_pair / 0 with_outer_loop vs "
                    "src/dsv41_*.cpp %d / %d: every Mistral 5 MME spec is unpaired (L3 / A4)"
                    % (
                        pair_counts.get("dsv41", {}).get("add_mme_pair", 0),
                        pair_counts.get("dsv41", {}).get("with_outer_loop", 0),
                    )
                ),
            },
            "EXPLICIT_TRANSPOSE_LDC_CANDIDATE": transpose_findings,
        },
    }
    return payload


def render_scan_mme(payload: Dict[str, Any]) -> str:
    s = payload["summary"]
    f = payload["findings"]
    lines: List[str] = []
    lines.append("# perf_atlas scan-mme")
    lines.append("")
    lines.append("- manifests: %s" % (", ".join(payload["inputs"]["manifests"]) or "_none_"))
    lines.append("- specs scanned: **%d**" % s["specs"])
    lines.append("- src files scanned: %d" % payload["inputs"]["src_cpp_files"])
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(
        _table(
            ["Finding", "Hits"],
            [
                ["MME1_IDLE (N <= 512)", s["MME1_IDLE"]],
                ["ODD_512_TILES", s["ODD_512_TILES"]],
                ["PARTIAL_LAST_TILE", s["PARTIAL_LAST_TILE"]],
                ["NON_128B_ALIGNED", s["NON_128B_ALIGNED"]],
                ["SHARED_INPUT_MERGE_CANDIDATE", s["SHARED_INPUT_MERGE_CANDIDATE"]],
                ["MISSING_MME_PAIR_OUTER_LOOP (mistral5/dsv41)", "%d / %d" % (
                    s["add_mme_pair"].get("mistral5", 0), s["add_mme_pair"].get("dsv41", 0))],
                ["with_outer_loop (mistral5/dsv41)", "%d / %d" % (
                    s["with_outer_loop"].get("mistral5", 0), s["with_outer_loop"].get("dsv41", 0))],
                ["EXPLICIT_TRANSPOSE_LDC_CANDIDATE", s["EXPLICIT_TRANSPOSE_LDC_CANDIDATE"]],
            ],
        )
    )
    lines.append("## By model (inferred from manifest filename prefix: dsv41_* vs m5_*)")
    lines.append("")
    by_model = s.get("by_model", {})
    bm_rows = []
    for mk in MME_MANIFEST_MODELS:
        bm = by_model.get(mk)
        if not bm:
            continue
        bm_rows.append(
            [
                mk,
                ", ".join(bm.get("manifests", [])) or "_none_",
                bm.get("specs", 0),
                bm.get("MME1_IDLE", 0),
                bm.get("ODD_512_TILES", 0),
                bm.get("PARTIAL_LAST_TILE", 0),
                bm.get("NON_128B_ALIGNED", 0),
                bm.get("SHARED_INPUT_MERGE_CANDIDATE", 0),
                ", ".join(str(v) for v in bm.get("M_values", [])),
            ]
        )
    lines.append(
        _table(
            ["model", "manifests", "specs", "MME1_IDLE", "ODD_512_TILES", "PARTIAL_LAST_TILE",
             "NON_128B_ALIGNED", "SHARED_INPUT_MERGE_CANDIDATE", "M values"],
            bm_rows,
        )
    )
    lines.append("")
    lines.append("## ODD_512_TILES (dual-MME parity break)")
    lines.append("")
    rows = [
        [e["N"], e["K"], e["a"], e["out"], e.get("tb"), _tiles(int(e["N"])),
         int(e["N"]) - (_tiles(int(e["N"])) - 1) * MME_TILE_COLS, e["count"], ", ".join(e["examples"][:2])]
        for e in f["ODD_512_TILES"]
    ]
    rows.sort(key=lambda r: (r[0], r[1]))
    lines.append(_table(["N", "K", "a", "out", "trans_b", "tiles", "last_tile_cols", "specs", "examples"], rows[:16]))
    if len(rows) > 16:
        lines.append("_... %d more groups in --json_" % (len(rows) - 16))
    lines.append("")
    lines.append("## MME1_IDLE (N <= 512; MME1 stays idle on 4w1h)")
    lines.append("")
    rows = [
        [e["N"], e["K"], e["a"], e["out"], e.get("tb"), e["count"], ", ".join(e["examples"][:2])]
        for e in f["MME1_IDLE"]
    ]
    rows.sort(key=lambda r: (r[0], r[1]))
    lines.append(_table(["N", "K", "a", "out", "trans_b", "specs", "examples"], rows[:16]))
    if len(rows) > 16:
        lines.append("_... %d more groups in --json_" % (len(rows) - 16))
    lines.append("")
    lines.append("## PARTIAL_LAST_TILE")
    lines.append("")
    rows = [
        [e["N"], e["K"], e["a"], e["out"], _tiles(int(e["N"])), int(e["N"]) % MME_TILE_COLS, e["count"], ", ".join(e["examples"][:2])]
        for e in f["PARTIAL_LAST_TILE"]
    ]
    rows.sort(key=lambda r: (r[0], r[1]))
    lines.append(_table(["N", "K", "a", "out", "tiles", "last_tile_cols", "specs", "examples"], rows[:12]))
    if len(rows) > 12:
        lines.append("_... %d more groups in --json_" % (len(rows) - 12))
    lines.append("")
    lines.append("## NON_128B_ALIGNED")
    lines.append("")
    rows = []
    for e in f["NON_128B_ALIGNED"]:
        ab = _elem_bytes(e.get("a"))
        ob = _elem_bytes(e.get("out"))
        bad = []
        if ab is not None and (int(e["K"]) * ab) % CACHELINE_BYTES != 0:
            bad.append("K*elem(a)=%dB" % int(int(e["K"]) * ab))
        if ob is not None and (int(e["N"]) * ob) % CACHELINE_BYTES != 0:
            bad.append("N*elem(out)=%dB" % int(int(e["N"]) * ob))
        rows.append([e["K"], e["N"], e["a"], e["out"], e["count"], "; ".join(bad), ", ".join(e["examples"][:2])])
    rows.sort(key=lambda r: (r[0], r[1]))
    lines.append(_table(["K", "N", "a", "out", "specs", "violations", "examples"], rows[:16]))
    if len(rows) > 16:
        lines.append("_... %d more groups in --json_" % (len(rows) - 16))
    lines.append("")
    lines.append("## SHARED_INPUT_MERGE_CANDIDATE (same M/K/a/b, completes an even 512-tile wave)")
    lines.append("")
    rows = [
        [c["n_large"], c["n_small"], c["n_combined"], c["tiles_before"], c["tiles_after"],
         "yes" if c["exact_fill"] else "no", c["dtype_parity"], c["spec_pairs"],
         ", ".join(c["examples"][:2])]
        for c in f["SHARED_INPUT_MERGE_CANDIDATE"]
    ]
    lines.append(_table(["N_large", "N_small", "combined", "tiles_before", "tiles_after", "exact_fill", "dtype", "spec_pairs", "examples"], rows[:10]))
    if len(rows) > 10:
        lines.append("_... %d more in --json_" % (len(rows) - 10))
    lines.append("")
    lines.append("## MISSING_MME_PAIR_OUTER_LOOP")
    lines.append("")
    g = f["MISSING_MME_PAIR_OUTER_LOOP"]["groups"]
    lines.append(
        _table(
            ["model", "files", "add_mme_pair", "with_outer_loop"],
            [[k, v["files"], v["add_mme_pair"], v["with_outer_loop"]] for k, v in sorted(g.items())],
        )
    )
    lines.append("- %s" % f["MISSING_MME_PAIR_OUTER_LOOP"]["detail"])
    lines.append("")
    lines.append("## EXPLICIT_TRANSPOSE_LDC_CANDIDATE")
    lines.append("")
    rows = [
        [t["kernel"], t["kernel_path"], t["reference_count"], t["loader_sites"],
         ", ".join(r["file"] for r in t["references"][:2])]
        for t in f["EXPLICIT_TRANSPOSE_LDC_CANDIDATE"]
    ]
    lines.append(_table(["kernel", "path", "symbol refs", "loader sites", "referenced from"], rows))
    lines.append("")
    if payload.get("warnings"):
        lines.append("## Warnings")
        lines.append("")
        for w in payload["warnings"]:
            lines.append("- %s" % w)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# scan-tpc
# ---------------------------------------------------------------------------


def _strip_comments(text: str) -> List[str]:
    """Remove // and /* */ comments while keeping line structure."""
    out: List[str] = []
    in_block = False
    for line in text.splitlines():
        res: List[str] = []
        j = 0
        while j < len(line):
            if in_block:
                k = line.find("*/", j)
                if k == -1:
                    j = len(line)
                    break
                in_block = False
                j = k + 2
            else:
                if line.startswith("//", j):
                    break
                if line.startswith("/*", j):
                    in_block = True
                    j += 2
                    continue
                res.append(line[j])
                j += 1
        out.append("".join(res))
    return out


def _kernel_stem(path: pathlib.Path) -> str:
    name = path.name
    if name.endswith("_gaudi2.c"):
        return name[: -len("_gaudi2.c")]
    if name.endswith(".c"):
        return name[:-2]
    return path.stem


def _is_protected_kernel(stem: str) -> Optional[str]:
    """Return the matching protection pattern, or None if the kernel is generic."""
    for pat in PROTECTED_KERNEL_PREFIXES:
        if stem.startswith(pat):
            return pat + "*"
    if stem.startswith("m5_moe_") and PROTECTED_KERNEL_MXFP4_RE.search(stem):
        return "m5_moe_*mxfp4*"
    return None


def _analyse_kernel(path: pathlib.Path) -> Dict[str, Any]:
    txt = _read_text(path)
    lines = _strip_comments(txt)
    loc = sum(1 for line in lines if line.strip())
    depth = 0
    loop_depths: List[int] = []
    pending_loop = False
    ld_in_loop = 0
    ld_total = 0
    st_total = 0
    for line in lines:
        if LOOP_HEADER_RE.search(line):
            pending_loop = True
        ld_hits = len(SCALAR_LD_G_RE.findall(line))
        ld_total += ld_hits
        st_total += len(SCALAR_ST_G_RE.findall(line))
        if loop_depths or pending_loop:
            ld_in_loop += ld_hits
        opens = line.count("{")
        closes = line.count("}")
        if pending_loop and opens and not line.rstrip().endswith(";"):
            pending_loop = False
            loop_depths.append(depth + opens)
        depth += opens - closes
        while loop_depths and depth < loop_depths[-1]:
            loop_depths.pop()
    return {
        "kernel": _kernel_stem(path),
        "path": _rel(path),
        "loc": loc,
        "scalar_ld_g_total": ld_total,
        "scalar_ld_g_in_loop": ld_in_loop,
        "scalar_st_g": st_total,
    }


def _load_spill_baseline(path: pathlib.Path) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if not path.is_file():
        return entries
    for line in _read_text(path).splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            st_l_v = int(parts[1])
            ld_l_v = int(parts[2])
        except ValueError:
            continue
        entries.append({"kernel": parts[0], "st_l_v": st_l_v, "ld_l_v": ld_l_v, "total": st_l_v + ld_l_v})
    return entries


def scan_tpc(kernels_dir: str = "tpc/kernels", spill_baseline: str = "tools/tpc_vlm_spill_baseline.txt") -> Dict[str, Any]:
    kroot = ROOT / kernels_dir
    kernels: List[Dict[str, Any]] = []
    if kroot.is_dir():
        for path in sorted(kroot.glob("*.c")):
            try:
                kernels.append(_analyse_kernel(path))
            except OSError:
                continue

    spill = _load_spill_baseline(ROOT / spill_baseline)
    hotspots = sorted((e for e in spill if e["total"] > 0), key=lambda e: (-e["total"], e["kernel"]))

    scalar_loops = sorted(
        (k for k in kernels if k["scalar_ld_g_in_loop"] > 0),
        key=lambda k: (-k["scalar_ld_g_in_loop"], k["kernel"]),
    )
    scalar_st = sorted((k for k in kernels if k["scalar_st_g"] > 0), key=lambda k: (-k["scalar_st_g"], k["kernel"]))
    large = sorted((k for k in kernels if k["loc"] > 250), key=lambda k: (-k["loc"], k["kernel"]))

    protected: List[Dict[str, Any]] = []
    glue: List[Dict[str, Any]] = []
    vliw_candidates: List[Dict[str, Any]] = []
    for k in kernels:
        prot = _is_protected_kernel(k["kernel"])
        if prot:
            protected.append({"kernel": k["kernel"], "path": k["path"], "loc": k["loc"], "protected_by": prot})
            continue
        if GLUE_KERNEL_RE.search(k["kernel"]):
            entry = {
                "kernel": k["kernel"],
                "path": k["path"],
                "loc": k["loc"],
                "scalar_ld_g_in_loop": k["scalar_ld_g_in_loop"],
                "scalar_st_g": k["scalar_st_g"],
                "detail": "standalone glue stage (quant/deq/rescale/transpose/to_f8/to_h8/bf16_add/pack/copy): fuse into producer/consumer (L5)",
            }
            glue.append(entry)
            if k["loc"] <= 140:
                vliw_candidates.append(
                    {
                        "kernel": k["kernel"],
                        "path": k["path"],
                        "loc": k["loc"],
                        "detail": "small pure pointwise/reduce glue kernel: candidate for V2.6 VLIW codegen",
                    }
                )

    def _tier(count: int) -> str:
        if count >= 4:
            return "HOT"
        return "INFO"

    payload = {
        "tool": "scan-tpc",
        "generated_at": _now_iso(),
        "inputs": {
            "kernels_dir": kernels_dir,
            "kernels_scanned": len(kernels),
            "spill_baseline": spill_baseline,
            "spill_entries": len(spill),
        },
        "summary": {
            "kernels_scanned": len(kernels),
            "SCALAR_DRAM_LOAD_LOOP": len(scalar_loops),
            "SCALAR_DRAM_LOAD_LOOP_hot": sum(1 for k in scalar_loops if k["scalar_ld_g_in_loop"] >= 4),
            "SCALAR_ST_G": len(scalar_st),
            "VLM_SPILL_HOTSPOTS": len(hotspots),
            "UNFUSED_GLUE_KERNEL": len(glue),
            "LARGE_KERNEL_ICACHE_WARN": len(large),
            "V26_VLIW_CODEGEN_CANDIDATE": len(vliw_candidates),
            "PROTECTED_HANDTUNED_HOTSPOT": len(protected),
        },
        "findings": {
            "SCALAR_DRAM_LOAD_LOOP": [
                {
                    "kernel": k["kernel"],
                    "path": k["path"],
                    "loc": k["loc"],
                    "in_loop": k["scalar_ld_g_in_loop"],
                    "total": k["scalar_ld_g_total"],
                    "tier": _tier(k["scalar_ld_g_in_loop"]),
                }
                for k in scalar_loops
            ],
            "SCALAR_ST_G": scalar_st,
            "VLM_SPILL_HOTSPOTS": hotspots,
            "UNFUSED_GLUE_KERNEL": glue,
            "LARGE_KERNEL_ICACHE_WARN": [
                {"kernel": k["kernel"], "path": k["path"], "loc": k["loc"]} for k in large
            ],
            "V26_VLIW_CODEGEN_CANDIDATE": vliw_candidates,
            "PROTECTED_HANDTUNED_HOTSPOT": protected,
        },
    }
    return payload


def render_scan_tpc(payload: Dict[str, Any]) -> str:
    s = payload["summary"]
    f = payload["findings"]
    lines: List[str] = []
    lines.append("# perf_atlas scan-tpc")
    lines.append("")
    lines.append("- kernels dir: `%s` (%d kernels scanned)" % (payload["inputs"]["kernels_dir"], payload["inputs"]["kernels_scanned"]))
    lines.append("- spill baseline: `%s` (%d entries)" % (payload["inputs"]["spill_baseline"], payload["inputs"]["spill_entries"]))
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(
        _table(
            ["Finding", "Kernels"],
            [
                ["SCALAR_DRAM_LOAD_LOOP (all / HOT >= 4)", "%d / %d" % (s["SCALAR_DRAM_LOAD_LOOP"], s["SCALAR_DRAM_LOAD_LOOP_hot"])],
                ["SCALAR_ST_G", s["SCALAR_ST_G"]],
                ["VLM_SPILL_HOTSPOTS", s["VLM_SPILL_HOTSPOTS"]],
                ["UNFUSED_GLUE_KERNEL", s["UNFUSED_GLUE_KERNEL"]],
                ["LARGE_KERNEL_ICACHE_WARN (> 250 LOC)", s["LARGE_KERNEL_ICACHE_WARN"]],
                ["V26_VLIW_CODEGEN_CANDIDATE", s["V26_VLIW_CODEGEN_CANDIDATE"]],
                ["PROTECTED_HANDTUNED_HOTSPOT", s["PROTECTED_HANDTUNED_HOTSPOT"]],
            ],
        )
    )
    lines.append("## SCALAR_DRAM_LOAD_LOOP (s_*_ld_g inside for/while)")
    lines.append("")
    rows = [[k["kernel"], k["in_loop"], k["total"], k["loc"], k["tier"]] for k in f["SCALAR_DRAM_LOAD_LOOP"][:15]]
    lines.append(_table(["kernel", "s_*_ld_g in loop", "total s_*_ld_g", "LOC", "tier"], rows))
    if len(f["SCALAR_DRAM_LOAD_LOOP"]) > 15:
        lines.append("_... %d more kernels in --json (loop-scoped counts; a single per-rank parameter fetch is benign, a per-tile scalar weight fetch is the scalar Top-K / gather long tail)_" % (len(f["SCALAR_DRAM_LOAD_LOOP"]) - 15))
    lines.append("")
    lines.append("## SCALAR_ST_G (baseline claims st_g=0 for every kernel)")
    lines.append("")
    rows = [[k["kernel"], k["scalar_st_g"], k["path"]] for k in f["SCALAR_ST_G"]]
    lines.append(_table(["kernel", "s_*_st_g", "path"], rows))
    lines.append("")
    lines.append("## VLM_SPILL_HOTSPOTS (tools/tpc_vlm_spill_baseline.txt, top 15)")
    lines.append("")
    rows = [[k["kernel"], k["st_l_v"], k["ld_l_v"], k["total"]] for k in f["VLM_SPILL_HOTSPOTS"][:15]]
    lines.append(_table(["kernel", "st_l_v", "ld_l_v", "total"], rows))
    lines.append("")
    lines.append("## UNFUSED_GLUE_KERNEL (excluding protected hand-tuned hotspots)")
    lines.append("")
    rows = [[k["kernel"], k["loc"], k["path"]] for k in f["UNFUSED_GLUE_KERNEL"]]
    lines.append(_table(["kernel", "LOC", "path"], rows))
    lines.append("")
    lines.append("## LARGE_KERNEL_ICACHE_WARN (> 250 non-comment LOC)")
    lines.append("")
    rows = [[k["kernel"], k["loc"]] for k in f["LARGE_KERNEL_ICACHE_WARN"]]
    lines.append(_table(["kernel", "LOC"], rows))
    lines.append("")
    lines.append("## V26_VLIW_CODEGEN_CANDIDATE (small unfused glue, not protected)")
    lines.append("")
    rows = [[k["kernel"], k["loc"]] for k in f["V26_VLIW_CODEGEN_CANDIDATE"]]
    lines.append(_table(["kernel", "LOC"], rows))
    lines.append("")
    lines.append("## PROTECTED_HANDTUNED_HOTSPOT")
    lines.append("")
    rows = [[k["kernel"], k["loc"], k["protected_by"]] for k in f["PROTECTED_HANDTUNED_HOTSPOT"][:20]]
    lines.append(_table(["kernel", "LOC", "protected_by"], rows))
    if len(f["PROTECTED_HANDTUNED_HOTSPOT"]) > 20:
        lines.append("_... %d more in --json_" % (len(f["PROTECTED_HANDTUNED_HOTSPOT"]) - 20))
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# diagnose
# ---------------------------------------------------------------------------


def _num(d: Dict[str, Any], *names: str) -> Optional[float]:
    for n in names:
        if n in d:
            v = d[n]
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                return float(v)
    return None


def _looks_like_trace(obj: Any) -> bool:
    return isinstance(obj, dict) and any(k in obj for k in TRACE_HINT_KEYS)


def _collect_traces(obj: Any, path: Sequence[str], out: List[Dict[str, Any]], meta: Optional[Dict[str, Any]] = None) -> None:
    meta = dict(meta or {})
    if isinstance(obj, dict):
        local_meta = {k: v for k, v in obj.items() if isinstance(v, (int, float, str, bool))}
        merged = dict(meta)
        merged.update(local_meta)
        if isinstance(obj.get("traces"), dict):
            case = "/".join(p for p in path if p)
            for tkey, tval in obj["traces"].items():
                if _looks_like_trace(tval):
                    out.append({"case": case, "key": str(tkey), "values": tval, "meta": merged})
                else:
                    _collect_traces(tval, list(path) + [str(tkey)], out, merged)
            return
        if _looks_like_trace(obj):
            case = "/".join(p for p in path[:-1] if p)
            key = path[-1] if path else "trace"
            out.append({"case": case, "key": str(key), "values": obj, "meta": merged})
            return
        for k, v in obj.items():
            if k in ("floor_diff", "baseline_diff"):
                continue
            if isinstance(v, (dict, list)):
                _collect_traces(v, list(path) + [str(k)], out, merged)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _collect_traces(v, list(path) + [str(i)], out, meta)


def _parse_tick_csv(path: pathlib.Path) -> Tuple[Dict[str, Any], List[str]]:
    """Parse a raw 50 MHz DEVICE_TICK CSV into timeline traces.

    Supports the real DEVICE_TICK schema (``t_start_min`` / ``t_end_max`` and/or
    ``rel_start_us`` / ``rel_end_us``) as well as the legacy ``ts_tick`` /
    ``dur_tick`` schema.  Real-schema rows are grouped by ``rank`` so that a step
    CSV with dozens of distinct ``plan_tag`` rows stays ONE timeline trace per
    rank, preserving true MME/TPC overlap, per-op interval unions and gaps.
    """
    notes: List[str] = []
    raw_text = _read_text(path)
    if not raw_text.strip():
        raise ValueError("empty CSV trace: %s" % _rel(path))

    lines = raw_text.splitlines()
    hdr_reader = csv.reader(lines)
    try:
        header = [h.strip() for h in next(hdr_reader)]
    except StopIteration:
        header = []
    if not any(header):
        raise ValueError("empty CSV trace: %s" % _rel(path))
    reader = csv.DictReader(lines[1:], fieldnames=header)
    header_set = set(header)

    def col(*names: str) -> Optional[str]:
        for n in names:
            if n in header_set:
                return n
        return None

    c_rank = col("rank")
    c_mhz = col("mhz")
    c_host = col("host_ms")
    c_plan = col("plan_tag", "plan")
    c_op = col("op_name", "op")
    c_mme = col("is_mme")
    c_tstart = col("t_start_min")
    c_tend = col("t_end_max")
    c_has_end = col("has_end")
    c_dur_us = col("dur_us")
    c_rel_s = col("rel_start_us")
    c_rel_e = col("rel_end_us")
    c_sum_core = col("sum_core_us")
    c_avg_cores = col("avg_cores")
    c_start = col("ts_tick", "start_tick", "tick", "ts", "t_ticks", "start")
    c_end = col("end_tick", "te_tick", "end")
    c_dur = col("dur_tick", "dur", "dt_tick", "delta_tick", "duration_tick", "dur_ticks")

    real_schema = (c_tstart is not None) or (c_rel_s is not None and c_rel_e is not None)
    legacy_schema = (c_start is not None) or (c_dur is not None)
    if not real_schema and not legacy_schema:
        raise ValueError(
            "CSV header lacks a tick/time column; expected a DEVICE_TICK header with "
            "t_start_min/t_end_max (or rel_start_us/rel_end_us) or a legacy tick header with "
            "ts_tick/start_tick/tick/ts plus optional dur_tick/end_tick. Header was: %s"
            % ",".join(header)
        )
    has_core_metrics = (c_sum_core is not None) or (c_avg_cores is not None)

    def field(row: Dict[str, Any], name: Optional[str]) -> str:
        if not name:
            return ""
        v = row.get(name)
        return "" if v is None else str(v).strip()

    def fval(row: Dict[str, Any], name: Optional[str], default: float = 0.0) -> float:
        s = field(row, name)
        if not s:
            return default
        try:
            return float(s)
        except ValueError:
            return default

    def fopt(row: Dict[str, Any], name: Optional[str]) -> Optional[float]:
        s = field(row, name)
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None

    def iopt(row: Dict[str, Any], name: Optional[str]) -> Optional[int]:
        s = field(row, name)
        if not s:
            return None
        try:
            return int(float(s))
        except (ValueError, OverflowError):
            return None

    def flag(row: Dict[str, Any], name: Optional[str]) -> bool:
        s = field(row, name).lower()
        if not s:
            return False
        try:
            return int(float(s)) != 0
        except (ValueError, OverflowError):
            return s in ("true", "yes", "mme")

    # --- group rows ---------------------------------------------------------
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in reader:
        if row is None:
            continue
        core_us: Optional[float] = None
        if has_core_metrics:
            sc = fopt(row, c_sum_core)
            if sc is not None:
                core_us = sc
            else:
                ac = fopt(row, c_avg_cores)
                du = fopt(row, c_dur_us)
                if ac is not None and du is not None and du > 0.0:
                    core_us = ac * du
        ev: Dict[str, Any] = {
            "rank": field(row, c_rank) or "0",
            "mhz": fval(row, c_mhz, 50.0) or 50.0,
            "host_ms": fval(row, c_host, 0.0),
            "op": field(row, c_op) or "op",
            "is_mme": flag(row, c_mme),
            "core_us": core_us,
        }
        if real_schema:
            ts = iopt(row, c_tstart)
            te = iopt(row, c_tend)
            ev["t_start_min"] = None if ts is None else (ts & 0xFFFFFFFF)
            ev["t_end_max"] = None if te is None else (te & 0xFFFFFFFF)
            # None == "no has_end column / empty cell": fall through to t_end_max.
            ev["has_end"] = (
                flag(row, c_has_end) if (c_has_end is not None and field(row, c_has_end)) else None
            )
            ev["dur_us"] = fopt(row, c_dur_us)
            ev["rel_start_us"] = fopt(row, c_rel_s)
            ev["rel_end_us"] = fopt(row, c_rel_e)
            gkey = "rank_%s" % ev["rank"]
        else:
            start_tick = fval(row, c_start, 0.0)
            dur_tick = fval(row, c_dur, -1.0)
            end_tick = fval(row, c_end, -1.0)
            if end_tick < 0.0 and dur_tick >= 0.0:
                end_tick = start_tick + dur_tick
            ev["start_tick"] = start_tick
            ev["dur_tick"] = dur_tick
            ev["end_tick"] = end_tick
            gkey = field(row, c_plan) or "trace"
        groups.setdefault(gkey, []).append(ev)

    def _s32(x: int) -> int:
        x &= 0xFFFFFFFF
        if x >= 0x80000000:
            return x - 0x100000000
        return x

    def merge_intervals(iv: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
        merged: List[Tuple[float, float]] = []
        for s, e in sorted((s, e) for s, e in iv if e > s):
            if merged and s <= merged[-1][1]:
                if e > merged[-1][1]:
                    merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
        return merged

    def union_ms(iv: Sequence[Tuple[float, float]]) -> float:
        return sum(e - s for s, e in merge_intervals(iv))

    def overlap_ms(a: Sequence[Tuple[float, float]], b: Sequence[Tuple[float, float]]) -> float:
        if not a or not b:
            return 0.0
        total = 0.0
        a = sorted(a)
        b = sorted(b)
        i = j = 0
        while i < len(a) and j < len(b):
            lo = max(a[i][0], b[j][0])
            hi = min(a[i][1], b[j][1])
            if hi > lo:
                total += hi - lo
            if a[i][1] < b[j][1]:
                i += 1
            else:
                j += 1
        return total

    def avg_cores(core_sum_us: float, iv: Sequence[Tuple[float, float]]) -> Optional[float]:
        denom = union_ms(iv) * 1000.0
        if denom <= 0.0:
            return None
        return round(core_sum_us / denom, 3)

    if real_schema:
        ordered: List[Tuple[str, List[Dict[str, Any]]]] = [(k, groups[k]) for k in sorted(groups)]
    else:
        ordered = [("plan_%d" % i, groups[k]) for i, k in enumerate(sorted(groups))]

    traces: Dict[str, Dict[str, Any]] = {}
    for trace_key, rows in ordered:
        # ---- resolve the per-row [start, end] window ------------------------
        t0: Optional[int] = None
        if real_schema:
            starts = [r["t_start_min"] for r in rows if r["t_start_min"] is not None]
            if starts:
                t0 = starts[0]
                for v in starts[1:]:
                    if _s32(v - t0) < 0:
                        t0 = v
        else:
            # Resolve missing end ticks by the next start tick within the same rank.
            by_rank: Dict[str, List[Dict[str, Any]]] = {}
            for r in rows:
                by_rank.setdefault(r["rank"], []).append(r)
            for rank_rows in by_rank.values():
                rank_rows.sort(key=lambda r: r["start_tick"])
                for i, r in enumerate(rank_rows):
                    if r["end_tick"] < 0.0:
                        r["end_tick"] = (
                            rank_rows[i + 1]["start_tick"] if i + 1 < len(rank_rows) else r["start_tick"]
                        )

        intervals: List[Tuple[float, float]] = []
        mme_iv: List[Tuple[float, float]] = []
        tpc_iv: List[Tuple[float, float]] = []
        comm_iv: List[Tuple[float, float]] = []
        mme_all: List[Tuple[float, float]] = []
        tpc_all: List[Tuple[float, float]] = []
        all_ev: List[Tuple[str, float, float]] = []
        op_ivs: Dict[str, List[Tuple[float, float]]] = {}
        op_has_mme: Dict[str, bool] = {}
        op_has_tpc: Dict[str, bool] = {}
        core_by_op: Dict[Tuple[str, bool], List[Any]] = {}
        tpc_core_us = 0.0
        mme_core_us = 0.0
        tpc_core_iv: List[Tuple[float, float]] = []
        mme_core_iv: List[Tuple[float, float]] = []
        host_vals: List[float] = []
        host_lo: Optional[float] = None
        host_hi: Optional[float] = None

        for r in rows:
            mhz = r["mhz"] or 50.0
            if real_schema:
                if r["t_start_min"] is not None and t0 is not None:
                    s_us = _s32(r["t_start_min"] - t0) / mhz
                    if r["has_end"] is False:
                        e_us = s_us
                    elif r["t_end_max"] is not None:
                        t_us = _s32(r["t_end_max"] - t0) / mhz
                        e_us = t_us if t_us > s_us else s_us
                    elif r["dur_us"] is not None and r["dur_us"] >= 0.0:
                        e_us = s_us + r["dur_us"]
                    elif r["rel_start_us"] is not None and r["rel_end_us"] is not None:
                        e_us = s_us + max(0.0, r["rel_end_us"] - r["rel_start_us"])
                    else:
                        e_us = s_us
                    s_ms, e_ms = s_us / 1000.0, e_us / 1000.0
                elif r["rel_start_us"] is not None:
                    s_ms = r["rel_start_us"] / 1000.0
                    e_ms = (r["rel_end_us"] / 1000.0) if r["rel_end_us"] is not None else s_ms
                    if e_ms < s_ms:
                        e_ms = s_ms
                else:
                    s_ms = e_ms = 0.0
            else:
                s_ms = r["start_tick"] / (mhz * 1000.0)
                e_ms = r["end_tick"] / (mhz * 1000.0)
            if e_ms < s_ms:
                e_ms = s_ms

            op = r["op"]
            is_mme = bool(r["is_mme"])
            is_comm = bool(COMM_OP_RE.search(op)) and not is_mme
            intervals.append((s_ms, e_ms))
            all_ev.append((op, s_ms, e_ms))
            if is_comm:
                comm_iv.append((s_ms, e_ms))
            elif is_mme:
                mme_iv.append((s_ms, e_ms))
            else:
                tpc_iv.append((s_ms, e_ms))
            if is_mme:
                mme_all.append((s_ms, e_ms))
                if e_ms > s_ms:
                    op_has_mme[op] = True
            else:
                tpc_all.append((s_ms, e_ms))
                if e_ms > s_ms:
                    op_has_tpc[op] = True
            op_ivs.setdefault(op, []).append((s_ms, e_ms))
            cu = r["core_us"]
            if cu is not None and cu > 0.0 and e_ms > s_ms:
                if is_mme:
                    mme_core_us += cu
                    mme_core_iv.append((s_ms, e_ms))
                else:
                    tpc_core_us += cu
                    tpc_core_iv.append((s_ms, e_ms))
                slot = core_by_op.get((op, is_mme))
                if slot is None:
                    slot = [0.0, []]
                    core_by_op[(op, is_mme)] = slot
                slot[0] += cu
                slot[1].append((s_ms, e_ms))
            h = r["host_ms"]
            host_vals.append(h)
            host_lo = h if host_lo is None else min(host_lo, h)
            host_hi = h if host_hi is None else max(host_hi, h)

        start = min((s for s, _ in intervals), default=0.0)
        end = max((e for _, e in intervals), default=0.0)
        span = max(0.0, end - start)
        act = union_ms(intervals)
        mme = union_ms(mme_iv)
        tpc = union_ms(tpc_iv)
        comm = union_ms(comm_iv)
        ov = overlap_ms(mme_iv, tpc_iv)
        other = max(0.0, span - act)
        if real_schema:
            host_span = max(host_vals) if (c_host is not None and host_vals) else span
        else:
            host_span = (host_hi - host_lo) if (host_lo is not None and host_hi is not None) else span
            host_span = max(host_span, span)

        # --- TRUE interval union per op (never the naive summed duration) ----
        op_union: Dict[str, float] = {op: union_ms(ivs) for op, ivs in op_ivs.items()}
        top_keys = [k for k, _ in sorted(op_union.items(), key=lambda kv: (-kv[1], kv[0]))[:12]]

        # --- alone time: family time not shadowed by the other engine --------
        mme_all_u = union_ms(mme_all)
        tpc_all_u = union_ms(tpc_all)
        alone_out: Dict[str, float] = {}
        for op in op_union:
            g = [(s, e) for s, e in op_ivs[op] if e > s]
            if not g:
                alone_out[op] = 0.0
                continue
            has_tpc = op_has_tpc.get(op, False)
            has_mme = op_has_mme.get(op, False)
            if has_tpc and not has_mme:
                other_iv: List[Tuple[float, float]] = mme_all
                other_u = mme_all_u
            elif has_mme and not has_tpc:
                other_iv = tpc_all
                other_u = tpc_all_u
            else:
                other_iv = [(s, e) for (o, s, e) in all_ev if o != op]
                other_u = union_ms(other_iv)
            alone_out[op] = max(0.0, union_ms(g + other_iv) - other_u)
        alone_ordered = {
            k: round(alone_out[k], 4) for k in sorted(alone_out, key=lambda k: (-op_union.get(k, 0.0), k))
        }

        # --- core occupancy from sum_core_us / avg_cores ---------------------
        if has_core_metrics:
            tpc_avg_cores = avg_cores(tpc_core_us, tpc_core_iv)
            mme_avg_cores = avg_cores(mme_core_us, mme_core_iv)
            ops_avg_cores: Dict[str, Optional[float]] = {}
            for k in top_keys:
                slot = core_by_op.get((k, False))
                val = avg_cores(slot[0], slot[1]) if slot is not None else None
                if val is None:
                    slot = core_by_op.get((k, True))
                    val = avg_cores(slot[0], slot[1]) if slot is not None else None
                ops_avg_cores[k] = val
        else:
            tpc_avg_cores = None
            mme_avg_cores = None
            ops_avg_cores = {k: None for k in top_keys}

        # --- gap distribution over the merged busy intervals ------------------
        merged = merge_intervals(intervals)
        gaps_us = [
            (merged[i + 1][0] - merged[i][1]) * 1000.0
            for i in range(len(merged) - 1)
            if merged[i + 1][0] > merged[i][1]
        ]
        n_gaps = len(gaps_us)
        if n_gaps == 0:
            gap_stats: Dict[str, Any] = {"count": 0, "mean_us": 0.0, "max_us": 0.0, "p95_us": 0.0}
        else:
            sg = sorted(gaps_us)
            gap_stats = {
                "count": n_gaps,
                "mean_us": round(sum(gaps_us) / n_gaps, 3),
                "max_us": round(sg[-1], 3),
                "p95_us": round(sg[min(n_gaps - 1, math.ceil(0.95 * n_gaps) - 1)], 3),
            }

        traces[trace_key] = {
            "span_ms": round(span, 4),
            "host_ms": round(host_span, 4),
            "active_ms": round(max(0.0, act - comm), 4),
            "mme_ms": round(mme, 4),
            "tpc_ms": round(tpc, 4),
            "overlap_ms": round(min(ov, mme, max(0.0, tpc - comm)), 4),
            "comm_gap_ms": round(comm, 4),
            "other_gap_ms": round(other, 4),
            "ops_union_ms": {k: round(op_union[k], 4) for k in top_keys},
            "ops_alone_ms": alone_ordered,
            "has_core_metrics": has_core_metrics,
            "tpc_avg_cores": tpc_avg_cores,
            "mme_avg_cores": mme_avg_cores,
            "ops_avg_cores": ops_avg_cores,
            "gap_stats": gap_stats,
        }
    if real_schema:
        notes.append(
            "DEVICE_TICK CSV: rows grouped by rank into one timeline per rank; ticks converted at the row "
            "mhz column (default 50 MHz) with 32-bit wrap-safe signed arithmetic relative to the earliest "
            "t_start_min; comm ops detected by op_name regex; ops_union_ms is the TRUE per-op interval "
            "union; ops_alone_ms is per-op time not shadowed by the other engine; core occupancy comes "
            "from sum_core_us/avg_cores when the header carries them."
        )
    else:
        notes.append(
            "Legacy tick CSV: rows grouped by plan_tag; ticks converted at the row mhz column "
            "(default 50 MHz); comm ops detected by op_name regex; ops_union_ms is the TRUE per-op "
            "interval union; ops_alone_ms is per-op time not shadowed by the other engine."
        )
    return {"cases": {_rel(path): {"traces": traces}}}, notes


def _detect_model(case: str, key: str, meta: Dict[str, Any]) -> str:
    blob = ("%s %s %s" % (case, key, " ".join(str(v) for v in meta.values()))).lower()
    if any(tok in blob for tok in ("mistral", "m5_", "pixtral", "gdp_wy", "idx_topk", "tp4_4k", "tp4_64k", "tp1_64k", "dsa_dec_b1", "dsa_mtp_verify", "dsa_pf")):
        return "mistral5"
    if any(tok in blob for tok in ("dsv41", "dsa_", "dspark", "dfly", "csa2", "engram")):
        return "dsv41"
    return "multi"


def _detect_regime(case: str, key: str, values: Dict[str, Any]) -> str:
    blob = ("%s %s" % (case, key)).lower()
    if any(tok in blob for tok in ("pf", "prefill", "cold")):
        return "R3-Prefill"
    if any(tok in blob for tok in ("vis", "pixtral", "prefix", "ttft", "image")):
        return "R4"
    if any(tok in blob for tok in ("dec", "_b1", "verify", "mtp", "decode")):
        span = _num(values, "span_ms") or 0.0
        if span > 50.0:
            return "R3-Prefill"
        return "R3-Decode"
    span = _num(values, "span_ms") or 0.0
    if span > 50.0:
        return "R3-Prefill"
    return "R3-Decode"


def bucket_shares(values: Dict[str, Any]) -> Dict[str, Any]:
    span = _num(values, "span_ms") or 0.0
    host = _num(values, "host_ms")
    if host is None:
        host = span
    mme = _num(values, "mme_ms") or 0.0
    tpc = _num(values, "tpc_ms") or 0.0
    ov = _num(values, "overlap_ms") or 0.0
    comm = _num(values, "comm_gap_ms") or 0.0
    other = _num(values, "other_gap_ms") or 0.0
    active = _num(values, "active_ms")
    if active is None:
        active = max(0.0, mme + tpc - ov)
    serving = _num(values, "serving_io_ms", "ttft_ms", "queue_ms") or 0.0
    resource = _num(values, "resource_wall_ms", "evict_ms") or 0.0
    host_extra = max(0.0, host - span)
    wall = max(span, host, active + comm + other + serving + resource)
    if wall <= 0.0:
        wall = 1e-9
    buckets = {
        "T_device_local": active,
        "T_comm_exposed": comm,
        "T_host_sync": other + host_extra,
        "T_serving_io": serving,
        "T_resource_wall": resource,
    }
    shares = {k: v / wall for k, v in buckets.items()}
    shares["overlap_ms"] = ov
    shares["overlap_share"] = ov / wall
    return {
        "wall_ms": wall,
        "buckets_ms": {k: round(v, 4) for k, v in buckets.items()},
        "overlap_ms": round(ov, 4),
        "shares": {k: round(v, 4) for k, v in shares.items()},
        "mme_ms": round(mme, 4),
        "tpc_ms": round(tpc, 4),
        "mme_shadowed": bool(mme < tpc),
        "mme_share_of_device": round(mme / active, 4) if active > 0 else 0.0,
        "tpc_share_of_device": round(tpc / active, 4) if active > 0 else 0.0,
    }


def _top_ops(values: Dict[str, Any], n: int = 5) -> List[Tuple[str, float]]:
    ops = values.get("ops_union_ms")
    if not isinstance(ops, dict):
        return []
    items = [(str(k), float(v)) for k, v in ops.items() if isinstance(v, (int, float))]
    items.sort(key=lambda kv: -kv[1])
    return items[:n]


def _diagnose_recommendations(
    agg: Dict[str, Any], regime: str, model: str, top_ops: Sequence[Tuple[str, float]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    shares = agg["shares"]
    dev = shares.get("T_device_local", 0.0)
    comm = shares.get("T_comm_exposed", 0.0)
    host = shares.get("T_host_sync", 0.0)
    serving = shares.get("T_serving_io", 0.0)
    resource = shares.get("T_resource_wall", 0.0)
    overlap = shares.get("overlap_share", 0.0)
    recs: List[Dict[str, Any]] = []
    cards: List[Dict[str, Any]] = []

    top_op_names = [k.lower() for k, _ in top_ops]
    top_op_blob = " ".join(top_op_names)
    glue_ops = [(k, v) for k, v in top_ops if re.search(r"(deq|quant|rescale|transpose|glue|gather|softmax|norm)", k.lower())]
    glue_ms = sum(v for _, v in glue_ops)
    device_ms = agg["buckets_ms"].get("T_device_local", 0.0) or 0.0
    glue_share_of_device = (glue_ms / device_ms) if device_ms > 0 else 0.0

    # --- MME shadow detection (L9 / A6) ----------------------------------
    if agg["mme_shadowed"] and dev > 0:
        parts = []
        ops = agg.get("ops_union_ms", {}) if isinstance(agg.get("ops_union_ms"), dict) else {}
        if isinstance(ops, dict):
            w1 = ops.get("moe_sram_w1")
            w2 = ops.get("moe_sram_w2")
            deq = ops.get("moe_deq_sram")
            if isinstance(w1, (int, float)) and isinstance(w2, (int, float)) and isinstance(deq, (int, float)):
                if (w1 + w2) < deq:
                    parts.append(
                        "moe_sram_w1+w2 = %.3f ms < moe_deq_sram = %.3f ms" % (w1 + w2, deq)
                    )
        cards.append(
            {
                "antipattern": "A6",
                "name": "Non-bottleneck / unfused / coarse-precision quantization",
                "condition": "mme_ms %.3f < tpc_ms %.3f: the MME is already shadowed by TPC"
                % (agg["mme_ms"], agg["tpc_ms"]),
                "evidence": parts,
                "precedents": ["F12", "F11", "F07"],
                "mitigation": "Do not lower MME precision yet (L9): attack the TPC critical-path owner first.",
            }
        )
        recs.append(
            {
                "score": dev,
                "law": "L9",
                "title": "MME is shadowed by TPC: fix the dominant TPC side first",
                "why": "mme_ms %.3f < tpc_ms %.3f (MME share of device %.1f%%)"
                % (agg["mme_ms"], agg["tpc_ms"], 100.0 * agg["mme_share_of_device"]),
                "actions": [
                    "Rank TPC ops by ops_union_ms and attack the top owner (deq / gather / softmax / topk).",
                    "Double-buffer the TPC stage against MME to grow overlap_ms (currently %.1f%% of wall)." % (100.0 * overlap),
                    "Re-measure before touching any MME precision (any MME speedup here is worth 0 ms).",
                ],
                "precedents": ["N11", "F12"],
                "red_cards": ["A6"],
            }
        )

    if glue_share_of_device >= 0.10:
        cards.append(
            {
                "antipattern": "A6",
                "name": "Unfused glue stage on the critical path",
                "condition": "glue ops (deq/quant/rescale/transpose/gather/softmax/norm) = %.1f%% of device time"
                % (100.0 * glue_share_of_device),
                "evidence": ["%s=%.3f ms" % (k, v) for k, v in glue_ops[:4]],
                "precedents": ["F11", "F12"],
                "mitigation": "Fuse the glue stage into its producer/consumer pass (L5); never add a standalone stage.",
            }
        )
        recs.append(
            {
                "score": dev * glue_share_of_device,
                "law": "L5",
                "title": "Fuse the glue ops into producer/consumer passes",
                "why": "glue ops = %.1f%% of device time (%s)"
                % (100.0 * glue_share_of_device, ", ".join("%s=%.3f" % (k, v) for k, v in glue_ops[:3]) or "n/a"),
                "actions": [
                    "Fold quant/dequant/norm/activation into the producer epilogue or the next kernel.",
                    "Run perf_atlas.py scan-tpc and treat UNFUSED_GLUE_KERNEL hits matching these ops as suspects.",
                    "Keep code_pool flat: each extra stage also costs a template.",
                ],
                "precedents": ["N13", "N23"],
                "red_cards": ["A6"],
            }
        )

    if "transpose" in top_op_blob:
        recs.append(
            {
                "score": dev * 0.6,
                "law": "L4",
                "title": "Replace the runtime transpose kernel with MME trans_a/trans_b/ldc",
                "why": "a transpose op is in the top-5 device ops",
                "actions": [
                    "Re-derive the operand layout so MME reads it directly (ds_ta / yi_nt pattern).",
                    "Use interleave256_cols + v_convert_h8_to_bf16_all_b for free de-interleave.",
                    "Run perf_atlas.py scan-mme and review EXPLICIT_TRANSPOSE_LDC_CANDIDATE.",
                ],
                "precedents": ["N24", "N14"],
                "red_cards": [],
            }
        )

    if any("topk" in n for n in top_op_names):
        recs.append(
            {
                "score": dev,
                "law": "L5",
                "title": "Move Top-K off the scalar DRAM loop onto 24-TPC pure VPU radix + tile_max pruning",
                "why": "a topk op is in the top-5 device ops",
                "actions": [
                    "Replace scalar s_*_ld_g top-k scans with 4-pass 16-bin radix + bitmap emit.",
                    "Add 128-key tile_max_u16 pruning so dead tiles cost one scalar compare.",
                    "Batch the verify indexer (T=4) and double-buffer gather||PV.",
                ],
                "precedents": ["N23", "N02"],
                "red_cards": ["A1"],
            }
        )

    # --- device-local MME-dominated --------------------------------------
    if dev >= 0.50 and not agg["mme_shadowed"]:
        recs.append(
            {
                "score": dev,
                "law": "L3",
                "title": "Balance the dual MME: trans_b=true, add_mme_pair + OUTER_LOOP, or 2w2h",
                "why": "device-local = %.1f%% of wall and MME >= TPC (mme %.3f >= tpc %.3f ms)"
                % (100.0 * dev, agg["mme_ms"], agg["tpc_ms"]),
                "actions": [
                    "Run perf_atlas.py scan-mme: eliminate MME1_IDLE (N <= 512) and ODD_512_TILES (odd ceil(N/512)).",
                    "Add even/odd add_mme_pair + with_outer_loop pairing where Mistral 5 currently has 0.",
                    "Merge same-(M,K,a,b) small matrices to complete a 512-column tile (e.g. 1536+512 -> 2048).",
                ],
                "precedents": ["N08", "N14", "N24"],
                "red_cards": ["A4"],
            }
        )
        cards.append(
            {
                "antipattern": "A4",
                "name": "Unbalanced dual-MME split",
                "condition": "device-local is MME-dominated: verify every hot spec is an even multiple of 512 columns",
                "evidence": ["mme %.3f ms vs tpc %.3f ms" % (agg["mme_ms"], agg["tpc_ms"])],
                "precedents": ["F06"],
                "mitigation": "Run scan-mme before changing any tiling; re-measure both C1 and C128.",
            }
        )
        if overlap < 0.02 and dev > 0:
            recs.append(
                {
                    "score": dev * 0.5,
                    "law": "L3",
                    "title": "Create MME||TPC overlap with double-buffered prefetch",
                    "why": "overlap is only %.1f%% of wall while device-local is %.1f%%"
                    % (100.0 * overlap, 100.0 * dev),
                    "actions": [
                        "Issue the next tile's TPC dequant/gather while the MME consumes the current tile.",
                        "Use 2-deep weight prefetch and ping-pong SRAM slots.",
                    ],
                    "precedents": ["N24", "N08"],
                    "red_cards": [],
                }
            )

    # --- comm exposed -----------------------------------------------------
    if comm >= 0.15:
        skew_hint = _num(agg, "_comm_n") or 0.0
        if skew_hint >= 100:
            recs.append(
                {
                    "score": comm,
                    "law": "L2",
                    "title": "Cut cross-rank skew with a symmetric Full TP split",
                    "why": "T_comm_exposed = %.1f%% of wall with %d comm gaps" % (100.0 * comm, int(skew_hint)),
                    "actions": [
                        "Replace static hot replicas / role splits with an equal-split Full TP layout.",
                        "Match MME column balance across ranks so no rank finishes early.",
                    ],
                    "precedents": ["N14", "N02"],
                    "red_cards": ["A2"],
                }
            )
        else:
            recs.append(
                {
                    "score": comm,
                    "law": "L7",
                    "title": "Attack the uniform collective wall without leaving the hardware chain",
                    "why": "T_comm_exposed = %.1f%% of wall" % (100.0 * comm),
                    "actions": [
                        "Reduce collective count and coalesce partial transfers.",
                        "Use the hardware SM2<->SM3 chain (1.87 ms class); do not move to a host round trip (2.7-4.2 ms class).",
                    ],
                    "precedents": ["N05", "N10"],
                    "red_cards": ["A3"],
                }
            )
        cards.append(
            {
                "antipattern": "A2",
                "name": "Static hotspot or static P/D partition",
                "condition": "T_comm_exposed = %.1f%% of wall: check whether the imbalance comes from static role/heat assignment"
                % (100.0 * comm),
                "evidence": ["comm_gap = %.3f ms" % agg["buckets_ms"].get("T_comm_exposed", 0.0)],
                "precedents": ["F02", "F03"],
                "mitigation": "Use symmetric Full TP or measured dynamic replication (L2).",
            }
        )

    # --- host sync --------------------------------------------------------
    if host >= 0.10:
        cards.append(
            {
                "antipattern": "A3",
                "name": "Host round trip replacing a hardware chain",
                "condition": "T_host_sync = %.1f%% of wall (>= 10%% threshold)" % (100.0 * host),
                "evidence": ["host_sync = %.3f ms" % agg["buckets_ms"].get("T_host_sync", 0.0)],
                "precedents": ["F05"],
                "mitigation": "Keep the loop inside SM2<->SM3 hardware chains and DirectDynMmeSet (L7).",
            }
        )
        recs.append(
            {
                "score": host,
                "law": "L7",
                "title": "Delete the host round trip: move the loop into a hardware chain",
                "why": "T_host_sync = %.1f%% of wall" % (100.0 * host),
                "actions": [
                    "Delete the drain/sync bubble (target: drain n=0) and coalesce flushes.",
                    "Use DirectDynMmeSet for dynamic descriptors instead of host patching.",
                    "Merge patch batches so one flush covers several stages.",
                ],
                "precedents": ["N05", "N10"],
                "red_cards": ["A3"],
            }
        )

    # --- serving io -------------------------------------------------------
    if serving >= 0.15 or (regime == "R4" and serving > 0.0):
        recs.append(
            {
                "score": max(serving, 0.15),
                "law": "L6",
                "title": "Raise the numerator: zero-copy prefix reuse, Prompt Lookup, dynamic tree",
                "why": "T_serving_io = %.1f%% of wall (regime %s)" % (100.0 * serving, regime),
                "actions": [
                    "Serve prefix slabs as zero-copy DevVA / NVMe mmap instead of re-uploading.",
                    "Enable Prompt Lookup + dynamic speculative tree and Guided FSM without slowdown.",
                    "Batch enqueue prefill and offload vision to a zero-HBM sidecar.",
                ],
                "precedents": ["N22", "N16", "N15"],
                "red_cards": ["A2"],
            }
        )

    # --- resource wall ----------------------------------------------------
    code_pool = _num(agg, "code_pool_mib") or 0.0
    evictions = _num(agg, "code_pool_evictions") or 0.0
    free_gib = _num(agg, "free_gib")
    if resource > 0.0 or code_pool >= CODE_POOL_HARD_CAP_MIB or evictions > 0 or (free_gib is not None and free_gib < 2.0):
        detail = []
        if code_pool:
            detail.append("code_pool=%.2f MiB (cap %.0f)" % (code_pool, CODE_POOL_HARD_CAP_MIB))
        if evictions:
            detail.append("evictions=%d" % int(evictions))
        if free_gib is not None:
            detail.append("free=%.2f GiB" % free_gib)
        cards.append(
            {
                "antipattern": "A5",
                "name": "Out-of-bounds or lossy forcing",
                "condition": "resource wall pressure: " + (", ".join(detail) or "T_resource_wall > 0"),
                "evidence": detail,
                "precedents": ["F09"],
                "mitigation": "Close the paper byte ledger first (L8); compact templates/buckets, never stack layers past the cap.",
            }
        )
        recs.append(
            {
                "score": max(resource, 0.2),
                "law": "L8",
                "title": "Close the HBM / SRAM / code_pool byte ledger before adding anything",
                "why": "resource pressure: " + (", ".join(detail) or "T_resource_wall share non-zero"),
                "actions": [
                    "Run the byte ledger (hbm_budget_ledger / preflight_env_check) before implementation.",
                    "Compact KV rows and unify page pools instead of adding resident layers.",
                    "Reclaim code_pool via shared templates and compact buckets (cap 75 MiB).",
                ],
                "precedents": ["N02", "N04", "N20"],
                "red_cards": ["A5"],
            }
        )

    # --- speculation numerator -------------------------------------------
    acc = _num(agg, "accept_rate", "acc")
    if acc is not None and acc < 0.35:
        recs.append(
            {
                "score": 0.35 - acc + 0.2,
                "law": "L6",
                "title": "Low acceptance: raise E[acc] before trimming step time",
                "why": "measured acceptance %.3f < 0.35" % acc,
                "actions": [
                    "Adopt a zero-training dynamic best-first tree (0Tr-FGCB-Tree) or Leviathan T>0.",
                    "Use Prompt Lookup for code/diff workloads.",
                    "Never shrink K without physically shrinking the verify bucket B_plan.",
                ],
                "precedents": ["N12", "N15", "N16"],
                "red_cards": ["A8"],
            }
        )

    # --- micro-tuning vs numerator ---------------------------------------
    if dev >= 0.50 and overlap > 0.0 and not recs:
        recs.append(
            {
                "score": dev * 0.3,
                "law": "L1",
                "title": "Re-capture the 50 MHz timeline before choosing the next lever",
                "why": "no single bucket dominates strongly enough to justify a rewrite",
                "actions": [
                    "Capture --profile-device-tick with total_dropped = 0 and re-run diagnose.",
                    "Only optimize an op holding >= 10% of the step.",
                ],
                "precedents": ["N11", "N18"],
                "red_cards": ["A1"],
            }
        )

    recs.sort(key=lambda r: -r["score"])
    seen = set()
    top: List[Dict[str, Any]] = []
    for r in recs:
        key = (r["law"], r["title"])
        if key in seen:
            continue
        seen.add(key)
        top.append(r)
        if len(top) >= 5:
            break
    for i, r in enumerate(top, 1):
        r["rank"] = i
    return top, cards


def diagnose(trace_path: str, model: str = "auto", regime: str = "auto", case: Optional[str] = None) -> Dict[str, Any]:
    path = pathlib.Path(trace_path)
    if not path.is_absolute():
        path = ROOT / trace_path
    if not path.is_file():
        raise SystemExit("[perf_atlas] trace not found: %s" % trace_path)

    notes: List[str] = []
    fmt = "unknown"
    if path.suffix.lower() == ".csv":
        data, notes = _parse_tick_csv(path)
        fmt = "device_tick_csv"
    else:
        data = _load_json(path)
        if _looks_like_trace(data):
            fmt = "flat_single_trace_json"
        else:
            fmt = "nested_summary_json"

    records: List[Dict[str, Any]] = []
    if isinstance(data, dict) and isinstance(data.get("cases"), dict):
        _collect_traces(data["cases"], [], records)
    else:
        _collect_traces(data, [], records)
    if not records:
        raise SystemExit("[perf_atlas] no trace-like records found in %s" % trace_path)

    if case:
        wanted = [c.strip().lower() for c in case.split(",") if c.strip()]
        records = [r for r in records if any(w in ("%s/%s" % (r["case"], r["key"])).lower() for w in wanted)]
        if not records:
            raise SystemExit("[perf_atlas] --case %r matched no trace" % case)

    analysed: List[Dict[str, Any]] = []
    all_shares: Dict[str, List[float]] = {}
    weights: List[float] = []
    resolved_models: List[str] = []
    resolved_regimes: List[str] = []
    for rec in records:
        values = rec["values"]
        meta = rec["meta"]
        m_model = model if model != "auto" else _detect_model(rec["case"], rec["key"], meta)
        m_regime = regime if regime != "auto" else _detect_regime(rec["case"], rec["key"], values)
        b = bucket_shares(values)
        top_ops = _top_ops(values, 6)
        analysed.append(
            {
                "case": rec["case"],
                "trace": rec["key"],
                "model": m_model,
                "regime": m_regime,
                "raw": {k: values.get(k) for k in TRACE_HINT_KEYS if k in values},
                "buckets": b,
                "top_ops": [{"op": k, "ms": round(v, 4)} for k, v in top_ops],
            }
        )
        resolved_models.append(m_model)
        resolved_regimes.append(m_regime)
        w = b["wall_ms"] or 1e-9
        weights.append(w)
        for k, v in b["shares"].items():
            all_shares.setdefault(k, []).append(v * w)

    weight_sum = sum(weights) or 1e-9
    agg_shares = {k: sum(v) / weight_sum for k, v in all_shares.items()}
    # Aggregate raw ms and ops for the recommendation engine.
    device_ms = sum(a["buckets"]["buckets_ms"]["T_device_local"] for a in analysed)
    comm_ms = sum(a["buckets"]["buckets_ms"]["T_comm_exposed"] for a in analysed)
    host_ms = sum(a["buckets"]["buckets_ms"]["T_host_sync"] for a in analysed)
    serving_ms = sum(a["buckets"]["buckets_ms"]["T_serving_io"] for a in analysed)
    resource_ms = sum(a["buckets"]["buckets_ms"]["T_resource_wall"] for a in analysed)
    mme_ms = sum(a["buckets"]["mme_ms"] for a in analysed)
    tpc_ms = sum(a["buckets"]["tpc_ms"] for a in analysed)
    agg = {
        "shares": agg_shares,
        "buckets_ms": {
            "T_device_local": round(device_ms, 4),
            "T_comm_exposed": round(comm_ms, 4),
            "T_host_sync": round(host_ms, 4),
            "T_serving_io": round(serving_ms, 4),
            "T_resource_wall": round(resource_ms, 4),
        },
        "mme_ms": round(mme_ms, 4),
        "tpc_ms": round(tpc_ms, 4),
        "mme_shadowed": bool(mme_ms < tpc_ms),
        "mme_share_of_device": round(mme_ms / device_ms, 4) if device_ms > 0 else 0.0,
        "tpc_share_of_device": round(tpc_ms / device_ms, 4) if device_ms > 0 else 0.0,
    }
    # Aggregate ops across traces for op-level rules.
    agg_ops: Dict[str, float] = {}
    for a in analysed:
        raw_ops = a["raw"].get("ops_union_ms")
        if isinstance(raw_ops, dict):
            for k, v in raw_ops.items():
                if isinstance(v, (int, float)):
                    agg_ops[str(k)] = agg_ops.get(str(k), 0.0) + float(v)
    if not agg_ops:
        for a in analysed:
            for item in a["top_ops"]:
                agg_ops[item["op"]] = agg_ops.get(item["op"], 0.0) + item["ms"]
    agg["ops_union_ms"] = agg_ops
    # fall back to top-level scalar metadata (code_pool, free_gib, acc) if present
    for rec in records:
        for k, v in rec["meta"].items():
            if k in ("code_pool_mib", "code_pool_evictions", "free_gib", "accept_rate") and k not in agg:
                agg[k] = v
    top_ops = sorted(agg_ops.items(), key=lambda kv: -kv[1])[:6]

    prim_model = resolved_models[0] if len(set(resolved_models)) == 1 else "multi"
    prim_regime = resolved_regimes[0] if len(set(resolved_regimes)) == 1 else resolved_regimes[0]
    recs, cards = _diagnose_recommendations(agg, prim_regime, prim_model, top_ops)

    payload = {
        "tool": "diagnose",
        "generated_at": _now_iso(),
        "trace_path": _rel(path),
        "trace_format": fmt,
        "model_filter": model,
        "regime_filter": regime,
        "case_filter": case,
        "resolved_model": prim_model,
        "resolved_regime": prim_regime,
        "traces": analysed,
        "aggregate": {
            "wall_ms": round(weight_sum, 4),
            "buckets_ms": agg["buckets_ms"],
            "shares": {k: round(v, 4) for k, v in agg_shares.items()},
            "mme_ms": agg["mme_ms"],
            "tpc_ms": agg["tpc_ms"],
            "mme_shadowed": agg["mme_shadowed"],
            "top_ops": [{"op": k, "ms": round(v, 4)} for k, v in top_ops],
        },
        "recommendations": recs,
        "red_cards": cards,
        "notes": notes,
    }
    return payload


def render_diagnose(payload: Dict[str, Any], patterns: Optional[Dict[str, Any]] = None) -> str:
    law_names = {}
    ap_names = {}
    if patterns:
        law_names = {l["id"]: l.get("name", "") for l in patterns.get("laws", [])}
        ap_names = {a["id"]: a.get("name", "") for a in patterns.get("antipatterns", [])}

    lines: List[str] = []
    lines.append("# perf_atlas diagnose")
    lines.append("")
    lines.append("- trace: `%s` (format: %s)" % (payload["trace_path"], payload["trace_format"]))
    lines.append("- model: **%s** | regime: **%s** | traces: %d" % (
        payload["resolved_model"], payload["resolved_regime"], len(payload["traces"])))
    lines.append("")
    if payload["notes"]:
        for n in payload["notes"]:
            lines.append("> %s" % n)
        lines.append("")

    lines.append("## 5-bucket shares")
    lines.append("")
    rows = []
    for t in payload["traces"]:
        b = t["buckets"]
        sh = b["shares"]
        rows.append(
            [
                ("%s/%s" % (t["case"], t["trace"])) if t["case"] else t["trace"],
                "%.3f" % b["wall_ms"],
                "%.3f" % b["mme_ms"],
                "%.3f" % b["tpc_ms"],
                _pct(sh.get("T_device_local", 0.0)),
                _pct(sh.get("T_comm_exposed", 0.0)),
                _pct(sh.get("T_host_sync", 0.0)),
                _pct(sh.get("T_serving_io", 0.0)),
                _pct(sh.get("T_resource_wall", 0.0)),
                _pct(sh.get("overlap_share", 0.0)),
                "YES" if b["mme_shadowed"] else "no",
            ]
        )
    lines.append(
        _table(
            ["trace", "wall ms", "mme ms", "tpc ms", "device_local", "comm_exposed", "host_sync", "serving_io", "resource_wall", "overlap", "MME shadowed"],
            rows,
        )
    )
    lines.append("")
    agg = payload["aggregate"]
    lines.append(
        "- aggregate shares: device_local **%s**, comm_exposed **%s**, host_sync **%s**, serving_io **%s**, resource_wall **%s**, overlap **%s**"
        % (
            _pct(agg["shares"].get("T_device_local", 0.0)),
            _pct(agg["shares"].get("T_comm_exposed", 0.0)),
            _pct(agg["shares"].get("T_host_sync", 0.0)),
            _pct(agg["shares"].get("T_serving_io", 0.0)),
            _pct(agg["shares"].get("T_resource_wall", 0.0)),
            _pct(agg["shares"].get("overlap_share", 0.0)),
        )
    )
    lines.append("")
    if agg["top_ops"]:
        lines.append("Top ops (ops_union_ms): " + ", ".join("`%s`=%.3f" % (o["op"], o["ms"]) for o in agg["top_ops"]))
        lines.append("")
    # NC-1 per-trace op detail: alone time, core occupancy and gap distribution.
    detail: List[str] = []
    for t in payload["traces"]:
        raw = t.get("raw") if isinstance(t.get("raw"), dict) else {}
        alone = raw.get("ops_alone_ms")
        avgc = raw.get("ops_avg_cores")
        gs = raw.get("gap_stats")
        tpc_cores = raw.get("tpc_avg_cores")
        mme_cores = raw.get("mme_avg_cores")
        if not (
            isinstance(alone, dict)
            or isinstance(avgc, dict)
            or isinstance(gs, dict)
            or isinstance(tpc_cores, (int, float))
            or isinstance(mme_cores, (int, float))
        ):
            continue
        label = ("%s/%s" % (t["case"], t["trace"])) if t["case"] else t["trace"]
        bits: List[str] = []
        if isinstance(tpc_cores, (int, float)) or isinstance(mme_cores, (int, float)):
            bits.append(
                "avg_cores: tpc=%s mme=%s"
                % (
                    ("%.3f" % tpc_cores) if isinstance(tpc_cores, (int, float)) else "n/a",
                    ("%.3f" % mme_cores) if isinstance(mme_cores, (int, float)) else "n/a",
                )
            )
        if isinstance(gs, dict):
            bits.append(
                "gaps: n=%s mean=%.3fus max=%.3fus p95=%.3fus"
                % (
                    gs.get("count", 0),
                    float(gs.get("mean_us") or 0.0),
                    float(gs.get("max_us") or 0.0),
                    float(gs.get("p95_us") or 0.0),
                )
            )
        if isinstance(alone, dict) and alone:
            top_alone = sorted(
                ((str(k), float(v)) for k, v in alone.items() if isinstance(v, (int, float))),
                key=lambda kv: -kv[1],
            )[:6]
            if top_alone:
                bits.append("alone_ms: " + ", ".join("`%s`=%.3f" % (k, v) for k, v in top_alone))
        if isinstance(avgc, dict) and avgc:
            top_avg = sorted(
                ((str(k), float(v)) for k, v in avgc.items() if isinstance(v, (int, float))),
                key=lambda kv: -kv[1],
            )[:6]
            if top_avg:
                bits.append("ops_avg_cores: " + ", ".join("`%s`=%.2f" % (k, v) for k, v in top_avg))
        if bits:
            detail.append("- `%s`: %s" % (label, " | ".join(bits)))
    if detail:
        lines.append("Per-trace op / core / gap detail:")
        lines.extend(detail)
        lines.append("")

    lines.append("## Top-5 prioritized recommendations")
    lines.append("")
    for r in payload["recommendations"]:
        lines.append("%d. **[%s] %s**" % (r["rank"], r["law"], r["title"]))
        if law_names.get(r["law"]):
            lines.append("   - law: `%s` %s" % (r["law"], law_names[r["law"]]))
        lines.append("   - why: %s" % r["why"])
        for a in r["actions"]:
            lines.append("   - do: %s" % a)
        lines.append("   - precedents: %s" % ", ".join(r["precedents"]))
        if r.get("red_cards"):
            lines.append("   - red cards to avoid: %s" % ", ".join(r["red_cards"]))
    if not payload["recommendations"]:
        lines.append("_no recommendation triggered by the current bucket profile_")
    lines.append("")

    lines.append("## Anti-pattern red cards")
    lines.append("")
    if not payload["red_cards"]:
        lines.append("_none triggered_")
    for c in payload["red_cards"]:
        lines.append("- **%s %s** -- %s" % (c["antipattern"], c["name"] or ap_names.get(c["antipattern"], ""), c["condition"]))
        for e in c.get("evidence", []):
            lines.append("  - evidence: %s" % e)
        lines.append("  - historical precedents: %s" % ", ".join(c["precedents"]))
        lines.append("  - mitigation: %s" % c["mitigation"])
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [v.strip() for v in str(value).split(",") if v.strip()]


def _validate_event(ev: Dict[str, Any], existing_ids: Sequence[str], allow_duplicate: bool) -> List[str]:
    errs: List[str] = []
    for field in REQUIRED_EVENT_FIELDS:
        if field not in ev:
            errs.append("missing required field: %s" % field)
    if errs:
        return errs
    extra = sorted(set(ev) - set(REQUIRED_EVENT_FIELDS))
    if extra:
        errs.append("unexpected field(s): %s" % ", ".join(extra))
    eid = str(ev["id"])
    if not re.match(r"^[A-Za-z][A-Za-z0-9_.-]{1,23}$", eid):
        errs.append("id %r must match ^[A-Za-z][A-Za-z0-9_.-]{1,23}$ (e.g. N25 / F13)" % eid)
    if eid in existing_ids and not allow_duplicate:
        errs.append("duplicate id %r already present in events.jsonl (use --allow-duplicate to override)" % eid)
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", str(ev["date"])):
        errs.append("date %r must be ISO YYYY-MM-DD" % ev["date"])
    if ev["model"] not in MODELS:
        errs.append("model %r must be one of %s" % (ev["model"], list(MODELS)))
    if ev["verdict"] not in VERDICTS:
        errs.append("verdict %r must be one of %s" % (ev["verdict"], list(VERDICTS)))
    if ev["bucket"] not in BUCKETS:
        errs.append("bucket %r must be one of %s" % (ev["bucket"], list(BUCKETS)))
    regimes = ev["regime"]
    if not isinstance(regimes, list) or not regimes:
        errs.append("regime must be a non-empty list")
    else:
        bad = [r for r in regimes if r not in REGIMES]
        if bad:
            errs.append("regime value(s) %s not in %s" % (bad, list(REGIMES)))
    for field in ("metric_before", "metric_after"):
        if not isinstance(ev[field], dict):
            errs.append("%s must be an object (dict)" % field)
    for field in ("laws_or_antipatterns", "caught_by_tool"):
        if not isinstance(ev[field], list):
            errs.append("%s must be a list" % field)
    if isinstance(ev["laws_or_antipatterns"], list):
        bad = [x for x in ev["laws_or_antipatterns"] if not re.match(r"^[LA]\d+$", str(x))]
        if bad:
            errs.append("laws_or_antipatterns entries must look like L1/L10/A1..A8, got %s" % bad)
    for field in ("wave", "commit_or_tag", "change", "delta_summary", "root_cause", "evidence"):
        if not str(ev[field]).strip():
            errs.append("%s must be a non-empty string" % field)
    if ev["provenance"] != "MEASURED":
        errs.append("provenance must be MEASURED (the atlas never stores estimates)")
    ev_path = str(ev["evidence"])
    if re.search(r"[A-Za-z]:[\\/]", ev_path) or ev_path.startswith("/"):
        errs.append("evidence must be a repo-relative reference, got an absolute path")
    return errs


def record(args: argparse.Namespace) -> int:
    events = load_events()
    existing_ids = [str(e.get("id")) for e in events]

    ev: Dict[str, Any] = {}
    if args.from_json:
        src = pathlib.Path(args.from_json)
        if not src.is_absolute():
            src = ROOT / args.from_json
        if not src.is_file():
            print("[FAIL] --from-json not found: %s" % args.from_json)
            return 1
        loaded = _load_json(src)
        if not isinstance(loaded, dict):
            print("[FAIL] --from-json must contain a single JSON object")
            return 1
        ev.update(loaded)

    overrides = {
        "id": args.id,
        "date": args.date,
        "model": args.model,
        "wave": args.wave,
        "commit_or_tag": args.commit,
        "verdict": args.verdict,
        "regime": args.regime,
        "bucket": args.bucket,
        "change": args.change,
        "delta_summary": args.delta,
        "root_cause": args.root_cause,
        "laws_or_antipatterns": args.laws,
        "caught_by_tool": args.caught_by,
        "evidence": args.evidence,
        "provenance": args.provenance,
    }
    for key, value in overrides.items():
        if value is None:
            continue
        if key in ("regime", "laws_or_antipatterns", "caught_by_tool"):
            ev[key] = _as_list(value)
        else:
            ev[key] = value
    ev.setdefault("metric_before", {})
    ev.setdefault("metric_after", {})
    ev.setdefault("provenance", "MEASURED")
    if "date" not in ev or not str(ev.get("date", "")).strip():
        ev["date"] = datetime.date.today().isoformat()
    ev.setdefault("regime", [])
    ev.setdefault("laws_or_antipatterns", [])
    ev.setdefault("caught_by_tool", [])

    # Stable field order matching the ledger schema.
    ordered = {k: ev[k] for k in REQUIRED_EVENT_FIELDS if k in ev}

    errs = _validate_event(ordered, existing_ids, args.allow_duplicate)
    if errs:
        print("[FAIL] events.jsonl validation failed (%d issue(s)):" % len(errs))
        for e in errs:
            print("  - %s" % e)
        return 1

    line = json.dumps(ordered, ensure_ascii=False, separators=(", ", ": "))
    per_tool = derived_catch_counts(list(events) + [ordered])

    if args.dry_run:
        print("[DRY-RUN] event validated, nothing written:")
        print(line)
        known = scorecard_tool_family(load_scorecard())
        unknown = [t for t in ordered["caught_by_tool"] if t not in known]
        if unknown:
            print("[DRY-RUN] warning: tool id(s) not in tools_scorecard.json: %s" % ", ".join(unknown))
        print("[DRY-RUN] resulting tool catch counts: %s" % json.dumps({k: per_tool.get(k, 0) for k in ordered["caught_by_tool"]}, sort_keys=True))
        return 0

    # Append exactly one JSON line, preserving LF and no BOM.
    existing_text = _read_text(EVENTS_PATH) if EVENTS_PATH.is_file() else ""
    if existing_text and not existing_text.endswith("\n"):
        existing_text += "\n"
    _write_text(EVENTS_PATH, existing_text + line + "\n")

    events = load_events()
    scorecard = sync_scorecard(events, write=True)
    known = scorecard_tool_family(scorecard)
    unknown = [t for t in ordered["caught_by_tool"] if t not in known]
    print("[OK] appended %s to %s (total nodes: %d)" % (ordered["id"], _rel(EVENTS_PATH), len(events)))
    print("[OK] recomputed catch_count in %s (total catches: %d)" % (
        _rel(SCORECARD_PATH), scorecard.get("catch_count_total", 0)))
    if unknown:
        print("[WARN] tool id(s) not mapped to any family in tools_scorecard.json: %s" % ", ".join(unknown))
    return 0


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def _brief_opportunities(mme_payload: Dict[str, Any], tpc_payload: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    mme_lines: List[str] = []
    tpc_lines: List[str] = []
    ms = mme_payload["summary"]
    mf = mme_payload["findings"]
    mme_lines.append(
        "ODD_512_TILES **%d** specs, MME1_IDLE **%d** specs, NON_128B_ALIGNED **%d** specs"
        % (ms["ODD_512_TILES"], ms["MME1_IDLE"], ms["NON_128B_ALIGNED"])
    )
    odd_ns = sorted({e["N"] for e in mf["ODD_512_TILES"]})
    if odd_ns:
        mme_lines.append("odd-tile N values: %s" % ", ".join(str(n) for n in odd_ns[:12]))
    idle_ns = sorted({e["N"] for e in mf["MME1_IDLE"]})
    if idle_ns:
        mme_lines.append("MME1_IDLE N values: %s" % ", ".join(str(n) for n in idle_ns[:12]))
    if mf["SHARED_INPUT_MERGE_CANDIDATE"]:
        best = mf["SHARED_INPUT_MERGE_CANDIDATE"][0]
        mme_lines.append("best same-input merge: %s" % best["detail"])
    pair = mf["MISSING_MME_PAIR_OUTER_LOOP"]["groups"]
    mme_lines.append(
        "add_mme_pair / with_outer_loop: mistral5 %d/%d vs dsv41 %d/%d"
        % (
            pair.get("mistral5", {}).get("add_mme_pair", 0),
            pair.get("mistral5", {}).get("with_outer_loop", 0),
            pair.get("dsv41", {}).get("add_mme_pair", 0),
            pair.get("dsv41", {}).get("with_outer_loop", 0),
        )
    )
    for t in mf["EXPLICIT_TRANSPOSE_LDC_CANDIDATE"]:
        mme_lines.append("runtime transpose candidate: `%s` (%d src refs)" % (t["kernel"], t["reference_count"]))

    ts = tpc_payload["summary"]
    tf = tpc_payload["findings"]
    tpc_lines.append(
        "SCALAR_DRAM_LOAD_LOOP **%d** kernels (%d HOT >= 4), SCALAR_ST_G **%d**, UNFUSED_GLUE **%d**, LARGE (>250 LOC) **%d**"
        % (
            ts["SCALAR_DRAM_LOAD_LOOP"],
            ts["SCALAR_DRAM_LOAD_LOOP_hot"],
            ts["SCALAR_ST_G"],
            ts["UNFUSED_GLUE_KERNEL"],
            ts["LARGE_KERNEL_ICACHE_WARN"],
        )
    )
    hot = [k for k in tf["SCALAR_DRAM_LOAD_LOOP"] if k["tier"] == "HOT"][:5]
    if hot:
        tpc_lines.append(
            "hottest scalar-loop kernels: " + ", ".join("`%s` (%d)" % (k["kernel"], k["in_loop"]) for k in hot)
        )
    for k in tf["SCALAR_ST_G"][:3]:
        tpc_lines.append("SCALAR_ST_G hit: `%s` (%d) -- baseline claims st_g=0" % (k["kernel"], k["scalar_st_g"]))
    if tf["VLM_SPILL_HOTSPOTS"]:
        top = tf["VLM_SPILL_HOTSPOTS"][:3]
        tpc_lines.append(
            "spill hotspots: " + ", ".join("`%s` (%d)" % (k["kernel"], k["total"]) for k in top)
        )
    tpc_lines.append(
        "V2.6 VLIW codegen candidates: %d | protected hand-tuned hotspots: %d"
        % (ts["V26_VLIW_CODEGEN_CANDIDATE"], ts["PROTECTED_HANDTUNED_HOTSPOT"])
    )
    return mme_lines, tpc_lines


def report(include_scans: bool = False) -> Dict[str, Any]:
    events = load_events()
    patterns = load_patterns()
    scorecard = load_scorecard()
    law_names = {l["id"]: l.get("name", "") for l in patterns.get("laws", [])}
    ap_names = {a["id"]: a.get("name", "") for a in patterns.get("antipatterns", [])}

    verdict_counts = {v: 0 for v in VERDICTS}
    model_counts: Dict[str, int] = {}
    bucket_counts: Dict[str, int] = {}
    regime_counts: Dict[str, int] = {}
    law_counts: Dict[str, int] = {}
    ap_counts: Dict[str, int] = {}
    tool_counts: Dict[str, int] = {}
    for ev in events:
        verdict_counts[ev.get("verdict", "?")] = verdict_counts.get(ev.get("verdict", "?"), 0) + 1
        model_counts[ev.get("model", "?")] = model_counts.get(ev.get("model", "?"), 0) + 1
        bucket_counts[ev.get("bucket", "?")] = bucket_counts.get(ev.get("bucket", "?"), 0) + 1
        for r in ev.get("regime", []) or []:
            regime_counts[r] = regime_counts.get(r, 0) + 1
        for tag in ev.get("laws_or_antipatterns", []) or []:
            if str(tag).startswith("L"):
                law_counts[tag] = law_counts.get(tag, 0) + 1
            elif str(tag).startswith("A"):
                ap_counts[tag] = ap_counts.get(tag, 0) + 1
        for tool in ev.get("caught_by_tool", []) or []:
            tool_counts[tool] = tool_counts.get(tool, 0) + 1

    stored_catches = {}
    for fam in scorecard.get("families", []):
        stored_catches[fam.get("id")] = fam.get("catch_count", 0)
    derived_fam_catches: Dict[str, int] = {}
    fam_of_tool = scorecard_tool_family(scorecard)
    for tool, cnt in tool_counts.items():
        fam = fam_of_tool.get(tool, "unmapped")
        derived_fam_catches[fam] = derived_fam_catches.get(fam, 0) + cnt
    drift = {k: {"stored": stored_catches.get(k, 0), "derived": derived_fam_catches.get(k, 0)}
             for k in set(stored_catches) | set(derived_fam_catches)
             if stored_catches.get(k, 0) != derived_fam_catches.get(k, 0)}

    positive = sum(1 for ev in events if str(ev.get("id", "")).startswith("N"))
    negative = sum(1 for ev in events if str(ev.get("id", "")).startswith("F"))

    mme_payload = scan_mme(["tools/*mme_manifest*.json"], "src", "tpc/kernels")
    tpc_payload = scan_tpc("tpc/kernels", "tools/tpc_vlm_spill_baseline.txt")
    mme_lines, tpc_lines = _brief_opportunities(mme_payload, tpc_payload)

    payload = {
        "tool": "report",
        "generated_at": _now_iso(),
        "totals": {
            "nodes": len(events),
            "positive_nodes": positive,
            "negative_nodes": negative,
            "verdicts": verdict_counts,
            "total_tool_catches": sum(tool_counts.values()),
        },
        "by_model": model_counts,
        "by_bucket": bucket_counts,
        "by_regime": regime_counts,
        "top_laws": sorted(law_counts.items(), key=lambda kv: (-kv[1], kv[0])),
        "top_antipatterns": sorted(ap_counts.items(), key=lambda kv: (-kv[1], kv[0])),
        "tool_catch_leaderboard": sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0])),
        "scorecard_drift": drift,
        "opportunities": {
            "mme": mme_lines,
            "tpc": tpc_lines,
            "scan_mme_summary": mme_payload["summary"],
            "scan_tpc_summary": tpc_payload["summary"],
        },
    }

    lines: List[str] = []
    lines.append("# g2m-perf-atlas report")
    lines.append("")
    lines.append("_generated %s from docs/perf_atlas/{events.jsonl,patterns.json,tools_scorecard.json}_" % payload["generated_at"])
    lines.append("")
    lines.append("## 1. Ledger totals")
    lines.append("")
    lines.append(
        _table(
            ["Metric", "Value"],
            [
                ["total nodes", len(events)],
                ["positive nodes (N*)", positive],
                ["negative nodes (F*)", negative],
                ["KEEP (wins)", verdict_counts.get("KEEP", 0)],
                ["REVERTED", verdict_counts.get("REVERTED", 0)],
                ["KILLED", verdict_counts.get("KILLED", 0)],
                ["INFRA", verdict_counts.get("INFRA", 0)],
                ["tool catches recorded", sum(tool_counts.values())],
                ["scorecard total", scorecard.get("catch_count_total", 0)],
            ],
        )
    )
    lines.append("## 2. Breakdown by model / bucket / regime")
    lines.append("")
    lines.append(_table(["model", "nodes"], sorted(model_counts.items(), key=lambda kv: -kv[1])))
    lines.append(_table(["bucket", "nodes"], sorted(bucket_counts.items(), key=lambda kv: -kv[1])))
    lines.append(_table(["regime", "nodes"], sorted(regime_counts.items(), key=lambda kv: -kv[1])))
    lines.append("## 3. Top cited laws and antipatterns")
    lines.append("")
    lines.append(
        _table(
            ["law", "citations", "name"],
            [[k, v, law_names.get(k, "")] for k, v in sorted(law_counts.items(), key=lambda kv: (-kv[1], kv[0]))],
        )
    )
    lines.append(
        _table(
            ["antipattern", "citations", "name"],
            [[k, v, ap_names.get(k, "")] for k, v in sorted(ap_counts.items(), key=lambda kv: (-kv[1], kv[0]))],
        )
    )
    lines.append("## 4. Tool catch leaderboard (derived from events.jsonl)")
    lines.append("")
    rows = []
    for tool, cnt in sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        fam = fam_of_tool.get(tool, "unmapped")
        rows.append([tool, fam, cnt])
    lines.append(_table(["tool", "family", "catches"], rows))
    lines.append("### Family rollup")
    lines.append("")
    fam_rows = []
    for fam in scorecard.get("families", []):
        fid = fam.get("id")
        fam_rows.append(
            [
                fid,
                fam.get("name", ""),
                fam.get("signal_to_noise", ""),
                stored_catches.get(fid, 0),
                derived_fam_catches.get(fid, 0),
                fam.get("cost", ""),
            ]
        )
    lines.append(_table(["family", "name", "S/N (1-5)", "stored catch_count", "derived", "cost"], fam_rows))
    if drift:
        lines.append("**Scorecard drift detected (run `perf_atlas.py record --dry-run` or re-sync):**")
        for k, v in drift.items():
            lines.append("- %s: stored %d vs derived %d" % (k, v["stored"], v["derived"]))
    else:
        lines.append("_scorecard catch_count is consistent with events.jsonl._")
    lines.append("")
    lines.append("## 5. Open opportunities (pre-RFC queue)")
    lines.append("")
    lines.append("### MME scan")
    for l in mme_lines:
        lines.append("- %s" % l)
    lines.append("")
    lines.append("### TPC scan")
    for l in tpc_lines:
        lines.append("- %s" % l)
    lines.append("")
    if include_scans:
        lines.append("### scan-mme detail")
        lines.append("")
        lines.append("```text")
        lines.append(render_scan_mme(mme_payload).rstrip())
        lines.append("```")
        lines.append("")
        lines.append("### scan-tpc detail")
        lines.append("")
        lines.append("```text")
        lines.append(render_scan_tpc(tpc_payload).rstrip())
        lines.append("```")
        lines.append("")
    return {"payload": payload, "markdown": "\n".join(lines).rstrip() + "\n"}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perf_atlas.py",
        description="g2m-perf-atlas: zero-dependency performance ledger, law library and explorer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--json", action="store_true", help="emit machine-readable JSON instead of Markdown")
        p.add_argument("--out", default=None, help="also write the rendered output to this path")

    p_mme = sub.add_parser("scan-mme", help="scan MME manifests and src/ for dual-MME anti-patterns")
    p_mme.add_argument("--manifests", default="tools/*mme_manifest*.json",
                       help="glob (or comma-separated globs) for MME manifests")
    p_mme.add_argument("--src-dir", default="src", help="source directory to scan")
    p_mme.add_argument("--kernels-dir", default="tpc/kernels", help="TPC kernels directory")
    add_common(p_mme)

    p_tpc = sub.add_parser("scan-tpc", help="scan TPC kernels and the VLM spill baseline")
    p_tpc.add_argument("--kernels-dir", default="tpc/kernels", help="TPC kernels directory")
    p_tpc.add_argument("--spill-baseline", default="tools/tpc_vlm_spill_baseline.txt",
                       help="VLM spill baseline file")
    add_common(p_tpc)

    p_diag = sub.add_parser("diagnose", help="bucket a 50 MHz trace and emit law-linked recommendations")
    p_diag.add_argument("--trace", required=True, help="trace file (raw 50 MHz CSV or JSON summary)")
    p_diag.add_argument("--model", default="auto", choices=["auto", "mistral5", "dsv41"])
    p_diag.add_argument("--regime", default="auto", choices=["auto"] + list(REGIMES))
    p_diag.add_argument("--case", default=None, help="optional comma-separated case/trace substring filter")
    add_common(p_diag)

    p_rec = sub.add_parser("record", help="validate and append one node to events.jsonl")
    p_rec.add_argument("--from-json", default=None, help="JSON file holding one event object")
    p_rec.add_argument("--id", default=None)
    p_rec.add_argument("--date", default=None)
    p_rec.add_argument("--model", default=None)
    p_rec.add_argument("--wave", default=None)
    p_rec.add_argument("--commit", default=None, help="commit_or_tag")
    p_rec.add_argument("--verdict", default=None)
    p_rec.add_argument("--regime", default=None, help="comma-separated regimes, e.g. R1,R3-Decode")
    p_rec.add_argument("--bucket", default=None)
    p_rec.add_argument("--change", default=None)
    p_rec.add_argument("--delta", default=None, help="delta_summary")
    p_rec.add_argument("--root-cause", default=None)
    p_rec.add_argument("--laws", default=None, help="comma-separated laws/antipatterns, e.g. L3,A4")
    p_rec.add_argument("--caught-by", default=None, help="comma-separated canonical tool ids")
    p_rec.add_argument("--evidence", default=None)
    p_rec.add_argument("--provenance", default=None, help="default MEASURED")
    p_rec.add_argument("--allow-duplicate", action="store_true")
    p_rec.add_argument("--dry-run", action="store_true")
    add_common(p_rec)

    p_rep = sub.add_parser("report", help="print the Markdown dashboard built from docs/perf_atlas/*")
    p_rep.add_argument("--include-scans", action="store_true", help="embed the full scan-mme / scan-tpc output")
    add_common(p_rep)

    p_val = sub.add_parser("validate", help="fail-closed check of events.jsonl schema, scorecard sync, and unmapped tools")
    add_common(p_val)

    p_sync = sub.add_parser("sync-scorecard", help="recompute tools_scorecard.json catch counts from events.jsonl")
    p_sync.add_argument("--dry-run", action="store_true", help="report changes without writing tools_scorecard.json")
    add_common(p_sync)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "scan-mme":
        patterns = [p.strip() for p in str(args.manifests).split(",") if p.strip()]
        payload = scan_mme(patterns, args.src_dir, args.kernels_dir)
        _emit(payload, render_scan_mme(payload), args.json, args.out)
        return 0

    if args.command == "scan-tpc":
        payload = scan_tpc(args.kernels_dir, args.spill_baseline)
        _emit(payload, render_scan_tpc(payload), args.json, args.out)
        return 0

    if args.command == "diagnose":
        payload = diagnose(args.trace, args.model, args.regime, args.case)
        text = render_diagnose(payload, load_patterns())
        _emit(payload, text, args.json, args.out)
        return 0

    if args.command == "record":
        return record(args)

    if args.command == "report":
        out = report(include_scans=args.include_scans)
        _emit(out["payload"], out["markdown"], args.json, args.out)
        return 0

    if args.command == "validate":
        events = load_events()
        scorecard = load_scorecard()
        seen_ids: List[str] = []
        errors: List[str] = []
        for idx, ev in enumerate(events, 1):
            errs = _validate_event(ev, seen_ids, allow_duplicate=False)
            if errs:
                errors.append(f"events.jsonl:{idx} ({ev.get('id', '?')}): " + "; ".join(errs))
            if ev.get("id"):
                seen_ids.append(str(ev["id"]))
        fam_of_tool = scorecard_tool_family(scorecard)
        per_tool = derived_catch_counts(events)
        unmapped = sorted(t for t in per_tool if t not in fam_of_tool)
        if unmapped:
            errors.append("unmapped tool id(s) in events.jsonl: " + ", ".join(unmapped))
        stored_total = int(scorecard.get("catch_count_total", -1))
        derived_total = sum(per_tool.values())
        if stored_total != derived_total:
            errors.append(f"scorecard catch_count_total drift: stored={stored_total} derived={derived_total}")
        for fam in scorecard.get("families", []):
            fid = fam.get("id", "unknown")
            stored_c = int(fam.get("catch_count", -1))
            derived_c = sum(per_tool.get(t, 0) for t in fam.get("representative_tools", []))
            if stored_c != derived_c:
                errors.append(f"scorecard family '{fid}' drift: stored={stored_c} derived={derived_c}")
        if scorecard.get("unmapped_tools"):
            errors.append("scorecard still lists unmapped_tools: " + ", ".join(scorecard["unmapped_tools"]))
        payload = {
            "total_events": len(events),
            "catch_count_total": derived_total,
            "unmapped_tools": unmapped,
            "errors": errors,
            "ok": not errors,
        }
        if errors:
            md = "[FAIL] perf_atlas validate found %d error(s):\n" % len(errors) + "\n".join("  - " + e for e in errors)
            _emit(payload, md, args.json, args.out)
            return 1
        md = "[PASS] perf_atlas validate: %d events valid, %d catches synced, 0 unmapped tools." % (len(events), derived_total)
        _emit(payload, md, args.json, args.out)
        return 0

    if args.command == "sync-scorecard":
        events = load_events()
        sc = sync_scorecard(events=events, write=not args.dry_run)
        md = "[%s] synced tools_scorecard.json from %d events: catch_count_total=%d, unmapped=%s" % (
            "DRY-RUN" if args.dry_run else "OK",
            len(events),
            sc.get("catch_count_total", 0),
            sc.get("unmapped_tools", []),
        )
        _emit(sc, md, args.json, args.out)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
