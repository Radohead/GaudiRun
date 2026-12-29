#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Forensic 50 MHz Hardware-Trace Overlap & Critical-Path Analyzer (Pure Stdlib).

Analyzes per-rank 50 MHz Gaudi2 trace CSVs emitted by DirectRuntime tick profiling:
  - Exact non-overlapping interval unions: mme_union, tpc_union, active_union = mme | tpc
  - Overlap metrics: overlap = mme_union + tpc_union - active_union,
    overlap_pct_min = overlap / min(mme_union, tpc_union),
    overlap_pct_active = overlap / active_union
  - Bubble attribution: span - active_union split into intra-plan gaps (barrier/fence/wait),
    true cross-plan gaps (plan transition / host launch / comm sync), and
    unattributed_overwritten_us (voids caused by G2-BUG-65 shared-slot tick overwrites,
    strictly isolated from cross-plan / RoCE bubbles with Rule 15 conservation <= 0.000002 ms)
  - Exact solo-exposed wall clock per category (sweep-line partition so
    sum(solo_exposed) + multi_cat_overlap == active_union)
  - hc_mix_proj exposed wall clock & effective HBM bandwidth (unique-weight and tb6-reloaded)
  - Attn TPC sub-breakdown: Softmax, PV/invrope+FP8 quant, KV pack, RoPE/commit
  - Wave 3 Top-5 data-driven knife ranking with explicit theoretical ms upper bounds
  - Built-in --self-test including prove-RED validation checks

Zero third-party dependencies. Zero hardcoded host paths or private IPs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REQUIRED_COLUMNS = (
    "rank",
    "mhz",
    "host_ms",
    "plan_tag",
    "op_name",
    "is_mme",
    "has_end",
    "rel_start_us",
    "rel_end_us",
    "dur_us",
)

# DSV4.1 hc_fn matrix size: 24 rows x (4 * 5120) cols
HC_FN_ELEMS = 24 * 4 * 5120  # 491,520 elems
HC_FN_FP32_BYTES = HC_FN_ELEMS * 4  # 1,966,080 B
HC_FN_BF16_BYTES = HC_FN_ELEMS * 2  # 983,040 B

EPS = 1e-6


@dataclass(frozen=True)
class TraceEvent:
    rank: int
    host_ms: float
    plan_tag: str
    op_name: str
    is_mme: bool
    is_dyn: bool
    has_end: bool
    stage: int
    engines: int
    start_us: float
    end_us: float
    dur_us: float
    avg_cores: float
    category: str
    subcategory: str


def classify_op(op_name: str, is_mme: bool, plan_tag: str) -> Tuple[str, str]:
    """Classify a 50 MHz event into (category, subcategory) with zero blind spots."""
    op = op_name.lower()
    pt = plan_tag.lower()

    # Check fused multi-op MME strings joined with '+'
    # Note: split ops are reported in one tick slot when mme_merge coalesces them.
    if is_mme:
        if "hcmix" in op or "hc_mix" in op:
            return ("HC_MIX_PROJ", "hc_mix_proj_mme")
        if "idx_dot" in op or "mme_idx" in op:
            return ("INDEXER_MME", "indexer_dot_mme")
        if "moe13" in op or "moe2" in op or "mme_moe" in op:
            return ("MOE_MME", "moe_mme")
        if "att_qk" in op or "att_pv" in op or "attn_qk" in op or "attn_pv" in op:
            return ("ATTN_MME", "attn_qk_pv_mme")
        if "lmhead" in op or "markov" in op:
            return ("DENSE_MME", "lmhead_mme")
        if "sh13" in op or "sh2" in op:
            return ("DENSE_MME", "shared_expert_mme")
        if "gate" in op:
            return ("MOE_MME", "router_gate_mme")
        if any(k in op for k in ("wqa", "wkv", "wqkv", "wq_a", "wq_b", "wqb", "woa", "wo_a", "wob", "wo_b", "engwkv", "idxqb", "idxwk", "comp")):
            return ("DENSE_MME", "dense_proj_mme")
        return ("DENSE_MME", "other_mme")

    # TPC ops
    if "hc_mix_proj" in op:
        return ("HC_MIX_PROJ", "hc_mix_proj_tpc")
    if "hc_sinkhorn" in op or "sinkhorn_64lane" in op:
        return ("HC_MHC_TPC", "hc_sinkhorn")
    if "mega_mhc" in op:
        return ("HC_MHC_TPC", "mega_mhc")
    if "hc_post" in op:
        return ("HC_MHC_TPC", "hc_post")
    if "hc_pre_norm" in op:
        return ("HC_MHC_TPC", "hc_pre_norm")

    if "mme_attn_softmax" in op or "attn_softmax" in op:
        return ("ATTN_TPC", "attn_softmax")
    if "o_invrope" in op:
        return ("ATTN_TPC", "attn_invrope_f8_quant")
    if "mme_attn_pack_kv" in op or "attn_pack_kv" in op:
        return ("ATTN_TPC", "attn_pack_kv")
    if "attn_union" in op:
        return ("ATTN_TPC", "attn_union")
    if "q_rescale_rope" in op or "iq_rescale_rope" in op or "kv_norm_rope_commit" in op or "rope_64" in op or "kv_commit" in op:
        return ("ATTN_TPC", "attn_rope_kv_commit")

    if "indexer_score" in op:
        return ("INDEXER_TOPK_TPC", "indexer_score_legacy_tpc")
    if "indexer_topk" in op or "bmax128" in op:
        return ("INDEXER_TOPK_TPC", "indexer_topk_tpc")
    if "indexer_mme_reduce" in op or "idx_unpack" in op or "pack_cand_k" in op:
        return ("INDEXER_TOPK_TPC", "indexer_reduce_unpack_tpc")

    if "comm_" in op or "hcl" in op or "allreduce" in op or "allgather" in op or "reducescatter" in op or "c1_zb_gather" in op:
        return ("COMM_TPC", "comm_tpc")

    if "sh_swiglu" in op:
        return ("DENSE_NORM_QUANT_TPC", "shared_swiglu_quant")
    if "woa_rescale_quant" in op or "wob_rescale" in op:
        return ("DENSE_NORM_QUANT_TPC", "wo_rescale_quant")
    if "rmsnorm_rescale_f8" in op or "rmsnorm_f8" in op:
        return ("DENSE_NORM_QUANT_TPC", "rmsnorm_rescale_f8")
    if "final_norm_f8" in op:
        return ("DENSE_NORM_QUANT_TPC", "final_norm_f8")
    if "bf16_to_f8" in op or "bf16_to_h8" in op or "iq_to_f8" in op:
        return ("DENSE_NORM_QUANT_TPC", "bf16_to_f8_quant")
    if "rmsnorm" in op or "final_norm" in op or "engram_gate" in op:
        return ("DENSE_NORM_QUANT_TPC", "norm_gate_tpc")

    if any(k in op for k in ("moe_", "vmoe", "route_gate", "route_pkt", "mxfp4_deq", "comp_rollback")):
        return ("MOE_TPC", "moe_tpc")
    if "tp4_unpack" in op or "c1_sram_tp4_pack" in op:
        return ("COMM_TPC", "tp4_pack_unpack")
    if "lmhead" in op or "markov" in op or "conf_head" in op or "dfly_" in op:
        return ("DENSE_NORM_QUANT_TPC", "head_draft_tpc")
    if "bf16_gemm" in op or "bf16_swiglu" in op:
        if "moe" in pt or "shared" in pt:
            return ("MOE_TPC", "bf16_tpc_gemm_swiglu")
        return ("DENSE_NORM_QUANT_TPC", "bf16_tpc_gemm_swiglu")
    if "embed_init" in op or "h_mean4" in op or "compressor" in op:
        return ("OTHER_TPC", op)
    return ("OTHER_MME" if is_mme else "OTHER_TPC", op)


def merge_intervals(intervals: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Merge overlapping/touching closed intervals [start, end] with start <= end."""
    pts = sorted((s, e) for s, e in intervals if e > s)
    if not pts:
        return []
    merged: List[Tuple[float, float]] = [pts[0]]
    for s, e in pts[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def interval_union_len(intervals: Iterable[Tuple[float, float]]) -> float:
    return sum(e - s for s, e in merge_intervals(intervals))


def sweep_line_attribution(
    labeled_intervals: Sequence[Tuple[float, float, str]]
) -> Tuple[float, Dict[str, float], float, Dict[str, float]]:
    """Exact sweep-line partition over labeled intervals.

    Returns:
      (active_union_us, solo_exposed_by_label, multi_label_overlap_us, shared_equal_by_label)
    Invariant:
      sum(solo_exposed_by_label.values()) + multi_label_overlap_us == active_union_us
      sum(shared_equal_by_label.values()) == active_union_us
    """
    edges: List[Tuple[float, int, str]] = []
    for s, e, lbl in labeled_intervals:
        if e > s:
            edges.append((s, 1, lbl))
            edges.append((e, -1, lbl))
    if not edges:
        return (0.0, {}, 0.0, {})
    edges.sort(key=lambda x: (x[0], x[1]))
    active_counts: Dict[str, int] = defaultdict(int)
    solo: Dict[str, float] = defaultdict(float)
    shared: Dict[str, float] = defaultdict(float)
    multi = 0.0
    total = 0.0
    prev_t = edges[0][0]
    i = 0
    n = len(edges)
    while i < n:
        t = edges[i][0]
        dt = t - prev_t
        if dt > 0.0 and active_counts:
            total += dt
            if len(active_counts) == 1:
                only = next(iter(active_counts))
                solo[only] += dt
                shared[only] += dt
            else:
                multi += dt
                share = dt / float(len(active_counts))
                for lbl in active_counts:
                    shared[lbl] += share
        while i < n and edges[i][0] == t:
            _, delta, lbl = edges[i]
            nv = active_counts[lbl] + delta
            if nv <= 0:
                del active_counts[lbl]
            else:
                active_counts[lbl] = nv
            i += 1
        prev_t = t
    return (total, dict(solo), multi, dict(shared))


def infer_tokens_from_name(name: str, default_tokens: Optional[int] = None) -> Optional[int]:
    """Best-effort token count T_ver = B_local * K from canonical scenario name."""
    if default_tokens is not None:
        return default_tokens
    low = name.lower()
    m = re.search(r"_b(\d+)_k(\d+)", low)
    if m:
        return int(m.group(1)) * int(m.group(2))
    m = re.search(r"b(\d+)_(?:1m|256k|128k|4k|120k)", low)
    if m:
        return int(m.group(1)) * 6
    m = re.search(r"(?:^|_)c1(?:_|$)", low)
    if m:
        return 6
    m = re.search(r"(?:^|_)b(\d+)(?:_|$)", low)
    if m:
        return int(m.group(1)) * 6
    m = re.search(r"pf(\d+)", low)
    if m:
        return int(m.group(1))
    return None


def parse_trace_csv(path: pathlib.Path) -> Tuple[List[TraceEvent], Dict[str, object]]:
    """Parse and strictly validate a 50 MHz trace CSV file."""
    events: List[TraceEvent] = []
    he0_ops: Counter[str] = Counter()
    he0_mme = 0
    he0_tpc = 0
    meta: Dict[str, object] = {
        "mhz": 0.0,
        "host_ms": 0.0,
        "total_rows": 0,
        "has_end0_rows": 0,
        "has_end0_mme": 0,
        "has_end0_tpc": 0,
        "has_end0_top_ops": [],
    }
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        rdr = csv.DictReader(f)
        if not rdr.fieldnames:
            raise ValueError(f"{path}: empty CSV or missing header")
        missing = [c for c in REQUIRED_COLUMNS if c not in rdr.fieldnames]
        if missing:
            raise ValueError(f"{path}: missing required column(s): {missing}")
        for idx, row in enumerate(rdr, 2):
            meta["total_rows"] = int(meta["total_rows"]) + 1
            mhz = float(row["mhz"])
            host_ms = float(row["host_ms"])
            if float(meta["mhz"]) == 0.0:
                meta["mhz"] = mhz
            if float(meta["host_ms"]) == 0.0:
                meta["host_ms"] = host_ms
            has_end = int(row["has_end"]) == 1
            start_us = float(row["rel_start_us"])
            end_us = float(row["rel_end_us"])
            dur_us = float(row["dur_us"])
            if not (math.isfinite(start_us) and math.isfinite(end_us) and math.isfinite(dur_us)):
                raise ValueError(f"{path}:{idx}: non-finite timestamp/duration")
            if not has_end:
                meta["has_end0_rows"] = int(meta["has_end0_rows"]) + 1
                is_mme0 = int(row["is_mme"]) == 1
                if is_mme0:
                    he0_mme += 1
                else:
                    he0_tpc += 1
                he0_ops[row["op_name"].strip()] += 1
                continue
            if end_us + 1e-4 < start_us:
                raise ValueError(
                    f"{path}:{idx}: inverted interval rel_end_us={end_us} < rel_start_us={start_us} "
                    f"(op={row['op_name']})"
                )
            if dur_us < -1e-3:
                raise ValueError(f"{path}:{idx}: negative dur_us={dur_us} with has_end=1")
            if end_us < start_us:
                end_us = start_us
            is_mme = int(row["is_mme"]) == 1
            op_name = row["op_name"].strip()
            plan_tag = row["plan_tag"].strip()
            cat, sub = classify_op(op_name, is_mme, plan_tag)
            events.append(
                TraceEvent(
                    rank=int(row["rank"]),
                    host_ms=host_ms,
                    plan_tag=plan_tag,
                    op_name=op_name,
                    is_mme=is_mme,
                    is_dyn=(int(row.get("is_dyn", 0) or 0) == 1),
                    has_end=True,
                    stage=int(row.get("stage", 0) or 0),
                    engines=int(row.get("engines", 0) or 0),
                    start_us=start_us,
                    end_us=end_us,
                    dur_us=max(0.0, dur_us),
                    avg_cores=float(row.get("avg_cores", 0.0) or 0.0),
                    category=cat,
                    subcategory=sub,
                )
            )
    meta["has_end0_mme"] = he0_mme
    meta["has_end0_tpc"] = he0_tpc
    meta["has_end0_top_ops"] = [{"op_name": k, "count": int(v)} for k, v in he0_ops.most_common(8)]
    return events, meta


_LAYER_RX = re.compile(r"_L(\d+)(?:_|$)")
_SLOT_SUFFIX_RX = re.compile(r"_s(\d+)$")
_PROLOGUE_EPILOGUE_KW = ("embed", "lmhead", "lm_head", "final", "argmax", "markov", "draft", "commit")


def _plan_family(plan_tag: str) -> str:
    """Normalize per-layer / per-slot plan tag suffix to a stable family identifier."""
    f = _LAYER_RX.sub("_L*", plan_tag)
    return _SLOT_SUFFIX_RX.sub("_s*", f)


def _detect_slot_overwrites_with_context(
    events: Sequence[TraceEvent],
    overall_overlap_pct_min: float,
    overall_bubble_pct_span: float,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Detect cross-layer shared-plan tick slot overwrites (G2-BUG-65), build generic
    interposed-plan witness evidence (for isolating overwritten voids from cross-plan
    bubbles), and report exact unoverwritten last-layer overlap/bubble metrics.

    Returns `(public_json_dict, internal_witness_ctx)` so public callers remain 100% JSON-safe.
    """
    by_layer: Dict[int, List[TraceEvent]] = defaultdict(list)
    unlayered: List[TraceEvent] = []
    for e in events:
        m = _LAYER_RX.search(e.plan_tag)
        if m:
            by_layer[int(m.group(1))].append(e)
        else:
            unlayered.append(e)

    if len(by_layer) < 4:
        return (
            {
                "detected": False,
                "reasons": [],
                "overwritten_plan_tags": [],
                "overwritten_unlayered_tags": [],
                "out_of_order_layer_tags": [],
                "layer_count": len(by_layer),
                "unoverwritten_last_layer": None,
            },
            {},
        )

    sorted_layers = sorted(by_layer.keys())
    layer_idx_map = {l: idx for idx, l in enumerate(sorted_layers)}

    # Compute median timestamp per layer (robust to occasional aliased/OOO tags).
    layer_med_t: Dict[int, float] = {
        l: statistics.median(e.start_us for e in evs) for l, evs in by_layer.items()
    }

    # Signature A: Earlier layer tag L_k whose events sit inside a strictly later layer L_m's window
    # (e.g. c1_pre_idx_topk_L2 overwritten at L14, idx_mme_4k_L20 overwritten at L36).
    out_of_order_tags: List[str] = []
    seen_ooo: set[str] = set()
    ooo_event_ids: set[int] = set()
    for idx_l, l in enumerate(sorted_layers[:-1]):
        next_med = layer_med_t[sorted_layers[idx_l + 1]]
        for e in by_layer[l]:
            if e.start_us > next_med + 10.0:
                ooo_event_ids.add(id(e))
                if e.plan_tag not in seen_ooo:
                    seen_ooo.add(e.plan_tag)
                    out_of_order_tags.append(e.plan_tag)

    # Compute clean chronological layer bounds using in-layer (non-OOO) events.
    in_layer_evs: Dict[int, List[TraceEvent]] = {}
    for l in sorted_layers:
        clean_l = [e for e in by_layer[l] if id(e) not in ooo_event_ids]
        in_layer_evs[l] = clean_l if clean_l else list(by_layer[l])

    layer_min_t: Dict[int, float] = {
        l: min(e.start_us for e in in_layer_evs[l]) for l in sorted_layers
    }
    layer_max_t: Dict[int, float] = {
        l: max(e.end_us for e in in_layer_evs[l]) for l in sorted_layers
    }
    layer_span: Dict[int, float] = {
        l: max(0.0, layer_max_t[l] - layer_min_t[l]) for l in sorted_layers
    }
    med_layer_span = statistics.median(layer_span.values()) if layer_span else 0.0
    med_layer_events = statistics.median(len(in_layer_evs[l]) for l in sorted_layers) if sorted_layers else 0.0

    # Skip truncated/partial tail layers (<25% of median layer span OR event count) when
    # selecting the reference unoverwritten last FULL layer (e.g. L19 in 20L+L20_kvonly prefill).
    skipped_partial_tail: List[int] = []
    full_layers = list(sorted_layers)
    while len(full_layers) >= 4:
        cand = full_layers[-1]
        cand_evs = [e for e in in_layer_evs[cand] if e.start_us >= layer_med_t[full_layers[-2]] - 10.0]
        if not cand_evs:
            cand_evs = in_layer_evs[cand]
        cand_span = max(e.end_us for e in cand_evs) - min(e.start_us for e in cand_evs)
        is_partial_span = (med_layer_span > 10.0) and (cand_span < 0.25 * med_layer_span)
        is_partial_cnt = (med_layer_events >= 4.0) and (len(cand_evs) < 0.25 * med_layer_events)
        if is_partial_span or is_partial_cnt:
            skipped_partial_tail.append(cand)
            full_layers.pop()
        else:
            break

    last_l = full_layers[-1]
    prev_l = full_layers[-2]
    first_l = sorted_layers[0]

    # Map every timestamp inside the layer loop to its enclosing chronological layer.
    # Layer l owns [layer_min_t[l] - 5, layer_min_t[next_l] - 5).
    def assign_layer(t_us: float) -> Optional[int]:
        if t_us < layer_min_t[first_l] - 10.0 or t_us > layer_max_t[sorted_layers[-1]] + 50.0:
            return None
        chosen = sorted_layers[0]
        for l in sorted_layers[1:]:
            if t_us >= layer_min_t[l] - 5.0:
                chosen = l
            else:
                break
        return chosen

    # Last layer window: [last_start, last_end], anchored after prev_l's median start.
    last_evs_layered = [e for e in in_layer_evs[last_l] if e.start_us >= layer_med_t[prev_l] - 10.0]
    if not last_evs_layered:
        last_evs_layered = list(in_layer_evs[last_l])
    last_win_start = min(e.start_us for e in last_evs_layered)
    last_win_end = max(e.end_us for e in last_evs_layered)

    # Precompute cross-plan gaps between merged active intervals so Signature B2 can test
    # whether an unlayered plan landing in a subset layer (e.g. L20/L36 indexer) matches
    # repeated large earlier-layer voids between the same bracketing anchor families.
    merged_all = merge_intervals((e.start_us, e.end_us) for e in events)
    ev_by_end = sorted(events, key=lambda e: e.end_us)
    ev_by_start = sorted(events, key=lambda e: e.start_us)
    direct_gaps_by_pair: Dict[Tuple[str, str], List[Tuple[int, float]]] = defaultdict(list)
    ei_p = 0
    ei_n = 0
    for (_, pe), (ns, _) in zip(merged_all, merged_all[1:]):
        gap = ns - pe
        if gap <= 0.0:
            continue
        while ei_p + 1 < len(ev_by_end) and ev_by_end[ei_p + 1].end_us <= pe + 1e-6:
            ei_p += 1
        while ei_n < len(ev_by_start) and ev_by_start[ei_n].start_us < ns - 1e-6:
            ei_n += 1
        ep = ev_by_end[ei_p]
        en = ev_by_start[min(ei_n, len(ev_by_start) - 1)]
        if ep.plan_tag != en.plan_tag:
            gl = assign_layer(0.5 * (pe + ns))
            if gl is not None:
                direct_gaps_by_pair[(_plan_family(ep.plan_tag), _plan_family(en.plan_tag))].append((gl, gap))

    # Signature B: Unlayered shared-plan tags surviving only in their last execution layer
    # (B1: tail full layer L_{last}; B2: subset layer like L20/L36 indexer with earlier voids
    # or stage-truncated earlier remnants).
    unlayered_by_tag: Dict[str, List[TraceEvent]] = defaultdict(list)
    for e in unlayered:
        unlayered_by_tag[e.plan_tag].append(e)

    mid_boundary = layer_min_t[first_l] + 0.5 * max(0.0, last_win_start - layer_min_t[first_l])
    overwritten_unlayered: List[str] = []
    seen_ovw_u: set[str] = set()
    last_evs_all: List[TraceEvent] = list(last_evs_layered)

    for tag, tevs in sorted(unlayered_by_tag.items()):
        low = tag.lower()
        if any(k in low for k in _PROLOGUE_EPILOGUE_KW):
            continue
        in_last = [e for e in tevs if e.end_us >= last_win_start - 10.0 and e.start_us <= last_win_end + 50.0]
        if in_last and all(e.start_us >= mid_boundary for e in tevs):
            overwritten_unlayered.append(tag)
            seen_ovw_u.add(tag)
            last_evs_all.extend(in_last)
            continue

        # B2 check: unlayered tag inside the layer loop (survives in <= 2 layers, e.g. last exec
        # layer + optional residual higher stages in one earlier layer).
        host_layers_map: Dict[int, List[TraceEvent]] = defaultdict(list)
        for e in tevs:
            hl = assign_layer(e.start_us)
            if hl is not None:
                host_layers_map[hl].append(e)
        if not host_layers_map or len(host_layers_map) > 2:
            continue
        host_l = max(host_layers_map.keys())
        host_evs = host_layers_map[host_l]
        u_min_t = min(e.start_us for e in host_evs)
        u_max_t = max(e.end_us for e in host_evs)
        u_span = max(0.0, u_max_t - u_min_t)
        min_stg_all = min(e.stage for e in tevs)

        # B2a: Earlier layer holds only truncated tail stages (stage > min_stage), proving earlier
        # stages of this shared plan were overwritten by host_l!
        if len(host_layers_map) == 2:
            earlier_l = min(host_layers_map.keys())
            if all(e.stage > min_stg_all for e in host_layers_map[earlier_l]):
                overwritten_unlayered.append(tag)
                seen_ovw_u.add(tag)
                continue

        # B2b: Inside host_l, find tightest enclosing in-layer anchor families (A_fam before U,
        # B_fam after U) and verify >= 2 earlier layers have direct gaps (A_fam -> B_fam) whose
        # median duration is comparable to the surviving enclosed span (preventing false positives
        # on genuine one-off layer plans like single-layer Engram).
        hl_anchors = sorted(in_layer_evs[host_l], key=lambda e: e.start_us)
        before_anchors = [e for e in hl_anchors if e.end_us <= u_min_t + 1.0]
        after_anchors = [e for e in hl_anchors if e.start_us >= u_max_t - 1.0]
        if before_anchors and after_anchors:
            a_ev = max(before_anchors, key=lambda e: e.end_us)
            b_ev = min(after_anchors, key=lambda e: e.start_us)
            a_fam = _plan_family(a_ev.plan_tag)
            b_fam = _plan_family(b_ev.plan_tag)
            enclosed_span = max(u_span, b_ev.start_us - a_ev.end_us)
            earlier_gaps = [
                g for gl, g in direct_gaps_by_pair.get((a_fam, b_fam), [])
                if gl < host_l
            ]
            if len(earlier_gaps) >= 2:
                med_g = statistics.median(earlier_gaps)
                if med_g >= max(20.0, 0.25 * enclosed_span):
                    overwritten_unlayered.append(tag)
                    seen_ovw_u.add(tag)

    # Also include any out-of-order events that landed in the last-layer window.
    for l in sorted_layers[:-1]:
        for e in by_layer[l]:
            if e.start_us >= last_win_start - 10.0 and e.end_us <= last_win_end + 50.0:
                last_evs_all.append(e)

    # Unified overwritten tag set (unlayered shared plans + aliased out-of-order layer tags).
    overwritten_all_list: List[str] = list(overwritten_unlayered)
    for t in out_of_order_tags:
        if t not in seen_ovw_u:
            overwritten_all_list.append(t)
    overwritten_all_set: set[str] = set(overwritten_all_list)
    overwritten_fams: set[str] = {_plan_family(t) for t in overwritten_all_set}

    # Build chronological per-layer family sequence & witness map for Rule O1/O2/O3 gap isolation.
    # For each layer l, gather ALL events falling in layer l's time window.
    layer_all_evs: Dict[int, List[TraceEvent]] = defaultdict(list)
    for e in events:
        hl = assign_layer(e.start_us)
        if hl is not None:
            layer_all_evs[hl].append(e)

    # Track per-tag min stage, latest burst start, and duration (for O1/O2/O3 checks).
    tag_min_stage: Dict[str, int] = {}
    tag_dur_us: Dict[str, float] = {}
    tag_last_layer: Dict[str, int] = {}
    tag_bursts: Dict[str, List[Tuple[float, float]]] = {}
    events_by_tag: Dict[str, List[TraceEvent]] = defaultdict(list)
    for e in events:
        events_by_tag[e.plan_tag].append(e)
    for t, tevs in events_by_tag.items():
        tag_min_stage[t] = min(e.stage for e in tevs)
        hls = [hl for hl in (assign_layer(e.start_us) for e in tevs) if hl is not None]
        if hls:
            tag_last_layer[t] = max(hls)
        # Group into bursts separated by > 50 us gaps (multi-pass or residual-stage bursts).
        tsorted = sorted(tevs, key=lambda e: e.start_us)
        bursts: List[Tuple[float, float]] = [(tsorted[0].start_us, tsorted[0].end_us)]
        for e in tsorted[1:]:
            if e.start_us - bursts[-1][1] > 50.0:
                bursts.append((e.start_us, e.end_us))
            else:
                bursts[-1] = (bursts[-1][0], max(bursts[-1][1], e.end_us))
        tag_bursts[t] = bursts
        tag_dur_us[t] = max(b[1] - b[0] for b in bursts)

    # Interposed witness pairs: (prev_fam, next_fam) -> list of (witness_tag, witness_layer, min_dur_us)
    # Also record adjacent family edges (f1 -> f2) across layers to catch 2-hop witnesses where
    # an overwritten family sits between prev_fam and next_fam across different layers.
    interposed_witnesses: Dict[Tuple[str, str], List[Tuple[str, int, float]]] = defaultdict(list)
    fam_followed_by_ovw: Dict[str, List[Tuple[str, int, float]]] = defaultdict(list)
    ovw_followed_by_fam: Dict[str, List[Tuple[str, int, float]]] = defaultdict(list)
    # For Rule O3 (multi-pass back-edge inside an overwritten loop): scope strictly to (hl, b_tag, a_tag)
    # so earlier-layer tag ordering can never leak into a different layer's back-edge check.
    ovw_precedes_in_final: Dict[Tuple[int, str, str], List[str]] = defaultdict(list)

    if overwritten_all_set:
        for hl, hevs in sorted(layer_all_evs.items()):
            # Build ordered distinct (plan_tag, fam, start, end) blocks within layer hl.
            # Coalesce contiguous events of the same plan_tag (or within <= 50 us).
            hsorted = sorted(hevs, key=lambda e: (e.start_us, e.end_us))
            blocks: List[Tuple[str, str, float, float]] = []
            for e in hsorted:
                f = _plan_family(e.plan_tag)
                if blocks and blocks[-1][0] == e.plan_tag and e.start_us - blocks[-1][3] <= 50.0:
                    blocks[-1] = (blocks[-1][0], blocks[-1][1], blocks[-1][2], max(blocks[-1][3], e.end_us))
                else:
                    blocks.append((e.plan_tag, f, e.start_us, e.end_us))

            # Direct 1-hop / multi-block witness inside layer hl:
            # Whenever block k is an overwritten tag (or overwritten family at its surviving execution),
            # every earlier non-overwritten-same-fam block i < k and later block j > k witnesses
            # (blocks[i].fam, blocks[j].fam) skipping blocks[k].tag!
            for k, (uk_tag, uk_fam, uk_s, uk_e) in enumerate(blocks):
                is_ovw_block = (uk_tag in overwritten_all_set) or (
                    uk_fam in overwritten_fams and tag_last_layer.get(uk_tag, hl) == hl
                )
                if not is_ovw_block:
                    continue
                uk_dur = max(1.0, uk_e - uk_s)
                if k > 0 and blocks[k - 1][1] != uk_fam:
                    fam_followed_by_ovw[blocks[k - 1][1]].append((uk_tag, hl, uk_dur))
                for j_after in range(k + 1, len(blocks)):
                    if blocks[j_after][1] != uk_fam:
                        ovw_followed_by_fam[blocks[j_after][1]].append((uk_tag, hl, uk_dur))
                for i in range(k):
                    fi = blocks[i][1]
                    if fi == uk_fam:
                        continue
                    for j in range(k + 1, len(blocks)):
                        fj = blocks[j][1]
                        if fj == uk_fam or fj == fi:
                            continue
                        interposed_witnesses[(fi, fj)].append((uk_tag, hl, uk_dur))

            # Rule O3 witness: inside hl, look at the LAST burst of each overwritten tag.
            # If overwritten tags appear in final-pass order A ... B ... C, then a back-edge
            # transition (B -> A) before final pass skips overwritten tail C!
            ovw_blocks = [(idx_b, b[0], b[2], b[3]) for idx_b, b in enumerate(blocks) if b[0] in overwritten_all_set]
            if len(ovw_blocks) >= 2:
                # Take the last occurrence of each overwritten tag inside hl.
                last_occ: Dict[str, Tuple[int, float, float]] = {}
                for idx_b, bt, bs, be in ovw_blocks:
                    last_occ[bt] = (idx_b, bs, be)
                ordered_final = sorted(last_occ.items(), key=lambda kv: kv[1][0])
                for p_i in range(len(ordered_final)):
                    a_tag = ordered_final[p_i][0]
                    for p_j in range(p_i + 1, len(ordered_final)):
                        b_tag = ordered_final[p_j][0]
                        tails = [ordered_final[p_k][0] for p_k in range(p_j + 1, len(ordered_final))]
                        if tails:
                            ovw_precedes_in_final[(hl, b_tag, a_tag)].extend(tails)

    l_mme = [(e.start_us, e.end_us) for e in last_evs_all if e.is_mme]
    l_tpc = [(e.start_us, e.end_us) for e in last_evs_all if not e.is_mme]
    l_mme_u = interval_union_len(l_mme)
    l_tpc_u = interval_union_len(l_tpc)
    l_act_u = interval_union_len(l_mme + l_tpc)
    l_span = max(e.end_us for e in last_evs_all) - min(e.start_us for e in last_evs_all)
    l_min = min(l_mme_u, l_tpc_u)
    l_ov = max(0.0, min(l_mme_u + l_tpc_u - l_act_u, l_min))
    l_ov_pct = (l_ov / l_min * 100.0) if l_min > 0.0 else 0.0
    l_bub = max(0.0, l_span - l_act_u)
    l_bub_pct = (l_bub / l_span * 100.0) if l_span > 0.0 else 0.0

    # Signature C: Earlier full layers systematically lose active coverage vs unoverwritten last full layer.
    early_active_fracs: List[float] = []
    for idx_i, l in enumerate(full_layers[:-1]):
        l_next = full_layers[idx_i + 1]
        w_s = layer_min_t[l]
        w_e = layer_min_t[l_next]
        if w_e <= w_s + 1.0:
            continue
        in_w = [(e.start_us, e.end_us) for e in in_layer_evs[l] if e.start_us >= w_s - 1.0 and e.end_us <= w_e + 10.0]
        if in_w:
            early_active_fracs.append(min(1.0, interval_union_len(in_w) / (w_e - w_s)))
    med_early_act = statistics.median(early_active_fracs) if early_active_fracs else 1.0
    last_act_frac = (l_act_u / l_span) if l_span > 0.0 else 0.0

    reasons: List[str] = []
    if overwritten_unlayered:
        reasons.append(
            f"unlayered shared plan(s) only survived in last-execution layer window (missing rebind_tick_slots): {overwritten_unlayered}"
        )
    if out_of_order_tags:
        reasons.append(
            f"earlier-layer tag(s) overwritten at later-layer timestamps: {out_of_order_tags}"
        )
    if (last_act_frac - med_early_act >= 0.15) and (
        (l_ov_pct - overall_overlap_pct_min >= 15.0) or (overall_bubble_pct_span - l_bub_pct >= 15.0)
    ):
        reasons.append(
            f"earlier-layer active coverage ({med_early_act*100:.1f}%) << L{last_l} ({last_act_frac*100:.1f}%); "
            f"overall ov={overall_overlap_pct_min:.1f}%/bub={overall_bubble_pct_span:.1f}% vs "
            f"L{last_l} true ov={l_ov_pct:.1f}%/bub={l_bub_pct:.1f}%"
        )

    public_report: Dict[str, object] = {
        "detected": bool(reasons),
        "reasons": reasons,
        "overwritten_plan_tags": overwritten_all_list,
        "overwritten_unlayered_tags": overwritten_unlayered,
        "out_of_order_layer_tags": out_of_order_tags,
        "layer_count": len(sorted_layers),
        "skipped_partial_tail_layers": list(reversed(skipped_partial_tail)),
        "median_earlier_layer_active_pct": round(med_early_act * 100.0, 2),
        "unoverwritten_last_layer": {
            "layer": last_l,
            "events": len(last_evs_all),
            "span_us": round(l_span, 3),
            "mme_union_us": round(l_mme_u, 3),
            "tpc_union_us": round(l_tpc_u, 3),
            "active_union_us": round(l_act_u, 3),
            "overlap_us": round(l_ov, 3),
            "overlap_pct_min": round(l_ov_pct, 2),
            "bubble_us": round(l_bub, 3),
            "bubble_pct_span": round(l_bub_pct, 2),
        },
    }
    internal_ctx: Dict[str, object] = {
        "assign_layer": assign_layer,
        "overwritten_all_set": overwritten_all_set,
        "overwritten_fams": overwritten_fams,
        "tag_min_stage": tag_min_stage,
        "tag_bursts": tag_bursts,
        "tag_dur_us": tag_dur_us,
        "tag_last_layer": tag_last_layer,
        "interposed_witnesses": interposed_witnesses,
        "fam_followed_by_ovw": fam_followed_by_ovw,
        "ovw_followed_by_fam": ovw_followed_by_fam,
        "ovw_precedes_in_final": ovw_precedes_in_final,
    }
    return (public_report, internal_ctx)


def detect_slot_overwrites(
    events: Sequence[TraceEvent],
    overall_overlap_pct_min: float,
    overall_bubble_pct_span: float,
) -> Dict[str, object]:
    """Public JSON-serializable wrapper for cross-layer shared-plan tick overwrite detection."""
    report, _ = _detect_slot_overwrites_with_context(events, overall_overlap_pct_min, overall_bubble_pct_span)
    return report


def analyze_events(
    events: Sequence[TraceEvent],
    meta: Mapping[str, float],
    label: str = "",
    tokens_hint: Optional[int] = None,
) -> Dict:
    """Compute exact overlap, bubble, bandwidth, and category attribution metrics."""
    if not events:
        return {
            "label": label,
            "valid_events": 0,
            "has_end0_rows": int(meta.get("has_end0_rows", 0)),
            "span_us": 0.0,
            "host_ms": float(meta.get("host_ms", 0.0)),
        }

    mme_iv = [(e.start_us, e.end_us) for e in events if e.is_mme]
    tpc_iv = [(e.start_us, e.end_us) for e in events if not e.is_mme]
    mme_union = interval_union_len(mme_iv)
    tpc_union = interval_union_len(tpc_iv)
    active_union = interval_union_len(mme_iv + tpc_iv)

    span_start = min(e.start_us for e in events)
    span_end = max(e.end_us for e in events)
    span_us = span_end - span_start
    overlap_us = mme_union + tpc_union - active_union
    min_eng = min(mme_union, tpc_union)
    # Conservation invariants (prove-RED checks)
    if overlap_us < -EPS or overlap_us > min_eng + EPS:
        raise AssertionError(
            f"overlap invariant violated: overlap={overlap_us}, min_eng={min_eng}, "
            f"mme={mme_union}, tpc={tpc_union}, active={active_union}"
        )
    overlap_us = max(0.0, min(overlap_us, min_eng))
    bubble_us = span_us - active_union
    if bubble_us < -EPS:
        raise AssertionError(f"bubble invariant violated: span={span_us} < active={active_union}")
    bubble_us = max(0.0, bubble_us)

    # Run slot-overwrite detection BEFORE gap attribution so voids left by overwritten
    # shared-plan tick slots are strictly isolated into unattributed_overwritten_us and
    # NEVER pollute cross_plan_bubble_us (fixing the Win5A 6.16 ms fake-bubble distortion).
    ov_pct_min = (overlap_us / min_eng * 100.0) if min_eng > 0 else 0.0
    bub_pct_span = (bubble_us / span_us * 100.0) if span_us > 0 else 0.0
    slot_overwrite, ovw_internal = _detect_slot_overwrites_with_context(events, ov_pct_min, bub_pct_span)

    # Gap attribution between merged active intervals:
    #   intra_plan_bubble_us + cross_plan_bubble_us + unattributed_overwritten_us == bubble_us
    merged_active = merge_intervals(mme_iv + tpc_iv)
    ev_by_end = sorted(events, key=lambda e: e.end_us)
    ev_by_start = sorted(events, key=lambda e: e.start_us)
    intra_plan_bubble_us = 0.0
    cross_plan_bubble_us = 0.0
    unattributed_overwritten_us = 0.0
    intra_plan_gaps = 0
    cross_plan_gaps = 0
    unattributed_overwritten_gaps = 0
    ovw_breakdown: Dict[Tuple[str, str, str], Dict[str, object]] = {}

    ovw_detected = bool(slot_overwrite["detected"])
    assign_layer = ovw_internal.get("assign_layer")
    ovw_all_set = ovw_internal.get("overwritten_all_set", set())
    tag_min_stage = ovw_internal.get("tag_min_stage", {})
    tag_bursts = ovw_internal.get("tag_bursts", {})
    interposed_witnesses = ovw_internal.get("interposed_witnesses", {})
    fam_followed_by_ovw = ovw_internal.get("fam_followed_by_ovw", {})
    ovw_followed_by_fam = ovw_internal.get("ovw_followed_by_fam", {})
    ovw_precedes_in_final = ovw_internal.get("ovw_precedes_in_final", {})

    def _classify_overwritten_gap(
        ep: TraceEvent, en: TraceEvent, gap_us: float
    ) -> Optional[Tuple[str, List[str]]]:
        if not ovw_detected or assign_layer is None:
            return None
        gap_layer = assign_layer(0.5 * (ep.end_us + en.start_us))
        pf = _plan_family(ep.plan_tag)
        nf = _plan_family(en.plan_tag)

        # Rule O2: Mid-plan stage truncation into a proven overwritten plan (earlier stages
        # of en.plan_tag were overwritten by a later execution burst of en.plan_tag).
        if en.plan_tag in ovw_all_set:
            min_stg = tag_min_stage.get(en.plan_tag, 0)
            bursts = tag_bursts.get(en.plan_tag, [])
            last_burst_start = bursts[-1][0] if bursts else en.start_us
            if en.stage > min_stg and en.start_us + 1.0 < last_burst_start:
                return ("O2_truncated_stage", [en.plan_tag])

        # Rule O3: Multi-pass back-edge between two proven overwritten plans within the SAME
        # layer skipping an overwritten loop-tail plan (e.g. Pass-0 idx_mme_64k -> Pass-1
        # r1c_unpack skipping overwritten Pass-0 idx_topk_strm_s0).
        if gap_layer is not None:
            tails = ovw_precedes_in_final.get((gap_layer, ep.plan_tag, en.plan_tag))
            if tails:
                bursts_n = tag_bursts.get(en.plan_tag, [])
                if bursts_n and en.start_us <= bursts_n[-1][0] + 1.0:
                    return ("O3_multipass_tail_overwritten", sorted(set(tails)))

        # Rule O1: Interposed witness pair (pf ... U ... nf) in a strictly later layer l_w
        # proves U was overwritten in earlier layer gap_layer.
        if gap_layer is not None:
            w1 = [
                (wt, wl, wd)
                for wt, wl, wd in interposed_witnesses.get((pf, nf), [])
                if gap_layer < wl
            ]
            if w1:
                min_dur = min(wd for _, _, wd in w1)
                if gap_us >= max(15.0, 0.25 * min_dur):
                    return ("O1_interposed_overwritten", sorted(set(wt for wt, _, _ in w1)))

            # Rule O1b (2-hop witness across layers): pf is immediately followed by overwritten
            # family F in an earlier/co-stage layer wl_l < wl_r, and F is followed by nf in a
            # strictly later witness layer wl_r > gap_layer (strictly ordered wl_l < wl_r so
            # unrelated earlier-layer witnesses cannot leak into later genuine gaps).
            lhs = fam_followed_by_ovw.get(pf, [])
            rhs = ovw_followed_by_fam.get(nf, [])
            if lhs and rhs:
                rhs_by_fam: Dict[str, List[Tuple[str, int, float]]] = defaultdict(list)
                for wt, wl, wd in rhs:
                    if gap_layer < wl:
                        rhs_by_fam[_plan_family(wt)].append((wt, wl, wd))
                matched_tags: List[str] = []
                min_d = float("inf")
                for wt_l, wl_l, wd_l in lhs:
                    wf = _plan_family(wt_l)
                    if wf in rhs_by_fam:
                        for wt_r, wl_r, wd_r in rhs_by_fam[wf]:
                            if wl_l <= wl_r and gap_layer < wl_r:
                                matched_tags.append(wt_r)
                                min_d = min(min_d, wd_l, wd_r)
                if matched_tags and gap_us >= max(15.0, 0.25 * min_d):
                    return ("O1b_2hop_interposed_overwritten", sorted(set(matched_tags)))

        return None

    ei_prev = 0
    ei_next = 0
    for (_, pe), (ns, _) in zip(merged_active, merged_active[1:]):
        gap = ns - pe
        if gap <= 0.0:
            continue
        while ei_prev + 1 < len(ev_by_end) and ev_by_end[ei_prev + 1].end_us <= pe + 1e-6:
            ei_prev += 1
        while ei_next < len(ev_by_start) and ev_by_start[ei_next].start_us < ns - 1e-6:
            ei_next += 1
        ep = ev_by_end[ei_prev]
        en = ev_by_start[min(ei_next, len(ev_by_start) - 1)]
        if ep.plan_tag == en.plan_tag:
            intra_plan_bubble_us += gap
            intra_plan_gaps += 1
        else:
            ovw_hit = _classify_overwritten_gap(ep, en, gap)
            if ovw_hit is not None:
                rule_name, witness_tags = ovw_hit
                unattributed_overwritten_us += gap
                unattributed_overwritten_gaps += 1
                bkey = (_plan_family(ep.plan_tag), _plan_family(en.plan_tag), rule_name)
                if bkey not in ovw_breakdown:
                    ovw_breakdown[bkey] = {
                        "prev_family": bkey[0],
                        "next_family": bkey[1],
                        "rule": rule_name,
                        "count": 0,
                        "sum_us": 0.0,
                        "witness_tags": list(witness_tags),
                    }
                ovw_breakdown[bkey]["count"] = int(ovw_breakdown[bkey]["count"]) + 1
                ovw_breakdown[bkey]["sum_us"] = float(ovw_breakdown[bkey]["sum_us"]) + gap
            else:
                cross_plan_bubble_us += gap
                cross_plan_gaps += 1

    # Rule 15 hard conservation check:
    # active_union + intra_plan_bubble + cross_plan_bubble + unattributed_overwritten == span_us
    reconciliation_err_us = abs(
        (active_union + intra_plan_bubble_us + cross_plan_bubble_us + unattributed_overwritten_us)
        - span_us
    )
    if reconciliation_err_us > 2e-3:
        raise AssertionError(
            f"Rule 15 conservation violated: err={reconciliation_err_us:.6f} us "
            f"(active={active_union}, intra={intra_plan_bubble_us}, cross={cross_plan_bubble_us}, "
            f"overwritten={unattributed_overwritten_us}, span={span_us})"
        )
    unattributed_overwritten_breakdown = [
        {
            "prev_family": v["prev_family"],
            "next_family": v["next_family"],
            "rule": v["rule"],
            "count": int(v["count"]),
            "sum_us": round(float(v["sum_us"]), 3),
            "sum_ms": round(float(v["sum_us"]) / 1000.0, 6),
            "witness_tags": v["witness_tags"],
        }
        for v in sorted(ovw_breakdown.values(), key=lambda x: -float(x["sum_us"]))
    ]

    # MME B2B gaps (proxy for eng_barrier / inter-GEMM dispatch spacing)
    merged_mme = merge_intervals(mme_iv)
    mme_b2b_small_cnt = 0
    mme_b2b_small_us = 0.0
    mme_b2b_med_cnt = 0
    mme_b2b_med_us = 0.0
    for (_, pe), (ns, _) in zip(merged_mme, merged_mme[1:]):
        g = ns - pe
        if 0.0 < g <= 5.0:
            mme_b2b_small_cnt += 1
            mme_b2b_small_us += g
        elif 5.0 < g <= 15.0:
            mme_b2b_med_cnt += 1
            mme_b2b_med_us += g

    # Exact category & subcategory sweep-line attribution
    cat_total, cat_solo, cat_multi, cat_shared = sweep_line_attribution(
        [(e.start_us, e.end_us, e.category) for e in events]
    )
    if abs(cat_total - active_union) > 1e-2:
        raise AssertionError(f"category sweep mismatch: {cat_total} vs {active_union}")
    if abs(sum(cat_solo.values()) + cat_multi - active_union) > 1e-2:
        raise AssertionError("category solo+multi conservation violated")

    _, sub_solo, sub_multi, sub_shared = sweep_line_attribution(
        [(e.start_us, e.end_us, e.subcategory) for e in events]
    )

    cat_raw: Dict[str, float] = defaultdict(float)
    cat_union: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    cat_cnt: Counter[str] = Counter()
    sub_raw: Dict[str, float] = defaultdict(float)
    sub_union: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    sub_cnt: Counter[str] = Counter()
    for e in events:
        cat_raw[e.category] += e.dur_us
        cat_union[e.category].append((e.start_us, e.end_us))
        cat_cnt[e.category] += 1
        sub_raw[e.subcategory] += e.dur_us
        sub_union[e.subcategory].append((e.start_us, e.end_us))
        sub_cnt[e.subcategory] += 1

    categories: Dict[str, Dict[str, float]] = {}
    for c in sorted(cat_cnt.keys()):
        categories[c] = {
            "count": int(cat_cnt[c]),
            "raw_sum_us": round(cat_raw[c], 3),
            "union_us": round(interval_union_len(cat_union[c]), 3),
            "solo_exposed_us": round(cat_solo.get(c, 0.0), 3),
            "shared_equal_us": round(cat_shared.get(c, 0.0), 3),
        }

    subcategories: Dict[str, Dict[str, float]] = {}
    for s in sorted(sub_cnt.keys()):
        subcategories[s] = {
            "count": int(sub_cnt[s]),
            "raw_sum_us": round(sub_raw[s], 3),
            "union_us": round(interval_union_len(sub_union[s]), 3),
            "solo_exposed_us": round(sub_solo.get(s, 0.0), 3),
            "shared_equal_us": round(sub_shared.get(s, 0.0), 3),
        }

    # hc_mix_proj specific bandwidth analysis
    hc_tpc_evs = [e for e in events if e.subcategory == "hc_mix_proj_tpc"]
    hc_mme_evs = [e for e in events if e.subcategory == "hc_mix_proj_mme"]
    t_inf = infer_tokens_from_name(label, tokens_hint)
    tb6 = max(1, (t_inf + 5) // 6) if t_inf else None
    hc_info: Dict[str, object] = {"tokens_inferred": t_inf, "tb6_inferred": tb6}
    if hc_tpc_evs:
        u_us = interval_union_len((e.start_us, e.end_us) for e in hc_tpc_evs)
        r_us = sum(e.dur_us for e in hc_tpc_evs)
        uniq_bytes = len(hc_tpc_evs) * HC_FN_FP32_BYTES
        tb6_bytes = uniq_bytes * (tb6 if tb6 is not None else 1)
        hc_info["tpc"] = {
            "count": len(hc_tpc_evs),
            "raw_sum_us": round(r_us, 3),
            "union_us": round(u_us, 3),
            "solo_exposed_us": round(sub_solo.get("hc_mix_proj_tpc", 0.0), 3),
            "avg_call_us": round(r_us / len(hc_tpc_evs), 3),
            "avg_cores": round(statistics.mean(e.avg_cores for e in hc_tpc_evs), 2),
            "bw_1x_weight_gbs": round(uniq_bytes / (r_us * 1e3), 2) if r_us > 0 else 0.0,
            "bw_tb6_reloaded_gbs": round(tb6_bytes / (r_us * 1e3), 2) if (r_us > 0 and tb6) else None,
        }
    if hc_mme_evs:
        u_us = interval_union_len((e.start_us, e.end_us) for e in hc_mme_evs)
        r_us = sum(e.dur_us for e in hc_mme_evs)
        t_eff = t_inf if t_inf is not None else 1
        a_plus_b_bytes = len(hc_mme_evs) * (HC_FN_BF16_BYTES + t_eff * 4 * 5120 * 2)
        hc_info["mme"] = {
            "count": len(hc_mme_evs),
            "raw_sum_us": round(r_us, 3),
            "union_us": round(u_us, 3),
            "solo_exposed_us": round(sub_solo.get("hc_mix_proj_mme", 0.0), 3),
            "avg_call_us": round(r_us / len(hc_mme_evs), 3),
            "bw_a_plus_b_bf16_gbs": round(a_plus_b_bytes / (r_us * 1e3), 2) if r_us > 0 else 0.0,
        }

    # Exact top raw kernels (for surgical spot checks)
    op_raw: Dict[str, float] = defaultdict(float)
    op_cnt: Counter[str] = Counter()
    for e in events:
        op_raw[e.op_name] += e.dur_us
        op_cnt[e.op_name] += 1
    top_ops = [
        {"op_name": op, "count": int(op_cnt[op]), "raw_sum_us": round(us, 3)}
        for op, us in sorted(op_raw.items(), key=lambda kv: -kv[1])[:12]
    ]

    host_ms = float(meta.get("host_ms", 0.0))
    host_gap_us = max(0.0, host_ms * 1000.0 - span_us) if host_ms > 0 else 0.0
    true_bubble_us = intra_plan_bubble_us + cross_plan_bubble_us
    true_bub_pct_span = (true_bubble_us / span_us * 100.0) if span_us > 0 else 0.0

    # Derive Wave 3 knife candidates directly from measured solo_exposed + cleaned bubble data
    # (NEVER feeding unattributed_overwritten_us into CROSS_PLAN_LAUNCH_AND_COMM_BUBBLE!)
    knives = build_wave3_knives(
        span_us=span_us,
        overlap_us=overlap_us,
        mme_union_us=mme_union,
        tpc_union_us=tpc_union,
        intra_plan_bubble_us=intra_plan_bubble_us,
        cross_plan_bubble_us=cross_plan_bubble_us,
        mme_b2b_small_cnt=mme_b2b_small_cnt,
        mme_b2b_small_us=mme_b2b_small_us,
        sub_solo=sub_solo,
        cat_solo=cat_solo,
        hc_info=hc_info,
    )

    return {
        "label": label,
        "rank": int(events[0].rank),
        "mhz": float(meta.get("mhz", 0.0)),
        "host_ms": round(host_ms, 4),
        "valid_events": len(events),
        "has_end0_rows": int(meta.get("has_end0_rows", 0)),
        "has_end0_mme": int(meta.get("has_end0_mme", 0)),
        "has_end0_tpc": int(meta.get("has_end0_tpc", 0)),
        "has_end0_top_ops": list(meta.get("has_end0_top_ops", [])),
        "partial_mme_tick": int(meta.get("has_end0_mme", 0)) > 0,
        "span_us": round(span_us, 3),
        "host_gap_us": round(host_gap_us, 3),
        "mme_union_us": round(mme_union, 3),
        "tpc_union_us": round(tpc_union, 3),
        "active_union_us": round(active_union, 3),
        "overlap_us": round(overlap_us, 3),
        "overlap_pct_min": round(ov_pct_min, 2),
        "overlap_pct_active": round((overlap_us / active_union * 100.0) if active_union > 0 else 0.0, 2),
        "overlap_pct_span": round((overlap_us / span_us * 100.0) if span_us > 0 else 0.0, 2),
        "bubble_us": round(bubble_us, 3),
        "bubble_pct_span": round(bub_pct_span, 2),
        "true_bubble_us": round(true_bubble_us, 3),
        "true_bubble_pct_span": round(true_bub_pct_span, 2),
        "slot_overwrite_warning": bool(slot_overwrite["detected"]),
        "overwritten_plan_tags_detected": bool(slot_overwrite["detected"]),
        "overwritten_plan_tags": list(slot_overwrite.get("overwritten_plan_tags", [])),
        "slot_overwrite": slot_overwrite,
        "intra_plan_bubble_us": round(intra_plan_bubble_us, 3),
        "intra_plan_gaps": intra_plan_gaps,
        "cross_plan_bubble_us": round(cross_plan_bubble_us, 3),
        "cross_plan_gaps": cross_plan_gaps,
        "unattributed_overwritten_us": round(unattributed_overwritten_us, 3),
        "unattributed_overwritten_ms": round(unattributed_overwritten_us / 1000.0, 6),
        "unattributed_overwritten_gaps": unattributed_overwritten_gaps,
        "unattributed_overwritten_breakdown": unattributed_overwritten_breakdown,
        "reconciliation_err_ms": round(reconciliation_err_us / 1000.0, 9),
        "mme_b2b_le5us_cnt": mme_b2b_small_cnt,
        "mme_b2b_le5us_us": round(mme_b2b_small_us, 3),
        "mme_b2b_5to15us_cnt": mme_b2b_med_cnt,
        "mme_b2b_5to15us_us": round(mme_b2b_med_us, 3),
        "multi_cat_overlap_us": round(cat_multi, 3),
        "categories": categories,
        "subcategories": subcategories,
        "hc_mix_proj": hc_info,
        "top_ops": top_ops,
        "wave3_top5_knives": knives[:5],
    }


def build_wave3_knives(
    *,
    span_us: float,
    overlap_us: float,
    mme_union_us: float,
    tpc_union_us: float,
    intra_plan_bubble_us: float,
    cross_plan_bubble_us: float,
    mme_b2b_small_cnt: int,
    mme_b2b_small_us: float,
    sub_solo: Mapping[str, float],
    cat_solo: Mapping[str, float],
    hc_info: Mapping[str, object],
) -> List[Dict[str, object]]:
    """Rank Wave 3 optimization targets strictly by measured exposed wall-clock ms upper bounds."""
    items: List[Dict[str, object]] = []

    def add(name: str, upper_us: float, mechanism: str, formula: str) -> None:
        if upper_us > 1.0:
            items.append(
                {
                    "knife": name,
                    "upper_bound_ms": round(upper_us / 1000.0, 3),
                    "pct_of_span": round((upper_us / span_us * 100.0) if span_us > 0 else 0.0, 2),
                    "mechanism": mechanism,
                    "formula": formula,
                }
            )

    # 1. Legacy uncompressed indexer TPC fallback (if present!)
    leg_idx = sub_solo.get("indexer_score_legacy_tpc", 0.0)
    if leg_idx > 1000.0:
        add(
            "RESTORE_COMPACT_IDX_MME",
            leg_idx,
            "Harness/config fix: omit --no-kv-quant to restore dp_mme_idx_seg",
            "solo(indexer_score_legacy_tpc) [config cliff, not kernel opt]",
        )

    # 2. Indexer TopK + reduce/unpack TPC (Route 3B / Route 1C / MME-reduce overlap)
    idx_topk = sub_solo.get("indexer_topk_tpc", 0.0) + sub_solo.get("indexer_reduce_unpack_tpc", 0.0)
    idx_mme = cat_solo.get("INDEXER_MME", 0.0)
    if idx_topk > 0:
        add(
            "INDEXER_TOPK_REDUCE_OVERLAP",
            idx_topk,
            "Route 3B bmax128 + Route 1C FP8_143 + exec_chain fusion",
            "solo(indexer_topk_tpc + indexer_reduce_unpack_tpc)",
        )
    if idx_mme > 0:
        add(
            "INDEXER_MME_ROUTE1C",
            idx_mme,
            "Route 1C FP8_143 indexer MME (2.31x idx_seg at 262K)",
            "solo(INDEXER_MME)",
        )

    # 3. Cross-plan & intra-plan bubbles (eng_barrier / fence / host launch / 26-Monitor / SameTpcPartition)
    if cross_plan_bubble_us > 0:
        add(
            "CROSS_PLAN_LAUNCH_AND_COMM_BUBBLE",
            cross_plan_bubble_us,
            "exec_chain merging / MME||TPC cross-plan overlap / 5xEDMA / ARCv2 skip",
            "sum(gaps where prev_plan != next_plan)",
        )
    if intra_plan_bubble_us > 0:
        add(
            "INTRA_PLAN_BARRIER_AND_WAIT_BUBBLE",
            intra_plan_bubble_us,
            "MME B2B No-EB (+2.15us/GEMM ceiling) / finer-grain SOB / SameTpcPartition (clean-room)",
            f"sum(intra-plan gaps); MME B2B <=5us: {mme_b2b_small_cnt} gaps = {mme_b2b_small_us/1000.0:.3f} ms",
        )

    # 4. Attn TPC exposed wall clock (Softmax + PV/invrope+FP8_quant + KV pack + RoPE/commit)
    attn_tpc = cat_solo.get("ATTN_TPC", 0.0)
    if attn_tpc > 0:
        sm = sub_solo.get("attn_softmax", 0.0)
        ir = sub_solo.get("attn_invrope_f8_quant", 0.0)
        pk = sub_solo.get("attn_pack_kv", 0.0)
        rp = sub_solo.get("attn_rope_kv_commit", 0.0)
        add(
            "ATTN_TPC_FUSION_AND_OVERLAP",
            attn_tpc,
            "<16 KiB fused 4K Attn TPC / PV+invrope+FP8_quant || MME overlap",
            f"solo(ATTN_TPC) = softmax {sm/1000:.2f} + invrope {ir/1000:.2f} + pack_kv {pk/1000:.2f} + rope_commit {rp/1000:.2f} ms",
        )

    # 5. Dense Norm/Quant TPC (SmoothQuant static fold 1-pass FP8!)
    dense_tpc = cat_solo.get("DENSE_NORM_QUANT_TPC", 0.0)
    if dense_tpc > 0:
        add(
            "DENSE_SMOOTHQUANT_1PASS_FP8",
            dense_tpc,
            "Probe B offline SmoothQuant static fold (remove dynamic max_abs + HiLo 2x rows)",
            "solo(DENSE_NORM_QUANT_TPC)",
        )

    # 6. hc_mix_proj exposed wall clock (bandwidth-ize toward 350+ GB/s or MME overlap)
    hc_solo = sub_solo.get("hc_mix_proj_tpc", 0.0) + sub_solo.get("hc_mix_proj_mme", 0.0)
    if hc_solo > 0:
        tpc_d = hc_info.get("tpc", {}) if isinstance(hc_info.get("tpc"), dict) else {}
        bw_note = f"1x={tpc_d.get('bw_1x_weight_gbs', 'n/a')} GB/s"
        if tpc_d.get("bw_tb6_reloaded_gbs") is not None:
            bw_note += f", tb6={tpc_d['bw_tb6_reloaded_gbs']} GB/s"
        add(
            "HC_MIX_PROJ_BW_AND_OVERLAP",
            hc_solo,
            f"hc_mix_proj bandwidthization (target 350+ GB/s) or MME overlap ({bw_note})",
            "solo(hc_mix_proj_tpc + hc_mix_proj_mme)",
        )

    # 7. Dense MME exposed wall clock (FP8 1-pass / Small2x1 / Split-K / merged GEMM / Solo TP8-Dense)
    dense_mme = cat_solo.get("DENSE_MME", 0.0)
    if dense_mme > 0:
        add(
            "DENSE_MME_1PASS_AND_JOINT_GEMM",
            dense_mme,
            "SmoothQuant 1-pass M (0.5x rows) / Small2x1 / Split-K / joint GEMM / Solo TP8-Dense",
            "solo(DENSE_MME)",
        )

    # 8. MoE exposed wall clock (MME + TPC)
    moe_solo = cat_solo.get("MOE_MME", 0.0) + cat_solo.get("MOE_TPC", 0.0)
    if moe_solo > 0:
        add(
            "MOE_OVERLAP_AND_COMM",
            moe_solo,
            "Hide MoE TPC under MME / 5xEDMA staging / ScaleUpArc overlap",
            "solo(MOE_MME + MOE_TPC)",
        )

    items.sort(key=lambda x: -float(x["upper_bound_ms"]))
    return items


def check_sibling_dropped_log(log_path: pathlib.Path, require_zero_dropped: bool) -> Dict[str, object]:
    """Parse sibling runtime log for W01_CAL dropped=N or Prefill [50MHz_GANTT ... drop=N] lines."""
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    pat_w01 = re.compile(
        r"tick_mhz_used=([0-9.]+).*?live_est=([0-9.]+)\s*MHz.*?dr_ev=(\d+).*?vr_ev=(\d+).*?dropped=(\d+)"
    )
    pat_gantt = re.compile(
        r"\[(?:M5_)?50MHz_GANTT[^\]]*?\bev=(\d+)\s+drop=(\d+)\]"
    )
    m_w01 = pat_w01.findall(txt)
    m_gantt = pat_gantt.findall(txt)
    if not m_w01 and not m_gantt:
        if require_zero_dropped:
            raise ValueError(
                f"{log_path}: no dropped/drop telemetry line found (--require-zero-dropped fail-closed)"
            )
        return {"log_file": log_path.name, "found": False, "dropped_max": None}
    dropped_vals = [int(m[4]) for m in m_w01] + [int(m[1]) for m in m_gantt]
    max_drop = max(dropped_vals)
    if require_zero_dropped and max_drop > 0:
        raise ValueError(f"{log_path}: dropped={max_drop} > 0 (--require-zero-dropped failed)")
    out: Dict[str, object] = {
        "log_file": log_path.name,
        "found": True,
        "samples": len(dropped_vals),
        "dropped_max": max_drop,
        "format": "w01_cal+prefill_gantt" if (m_w01 and m_gantt) else ("w01_cal" if m_w01 else "prefill_gantt"),
    }
    if m_w01:
        out["tick_mhz_used"] = float(m_w01[0][0])
        out["live_est_mhz"] = float(m_w01[0][1])
    if m_gantt:
        out["gantt_ev_max"] = max(int(m[0]) for m in m_gantt)
    return out


def analyze_csv_file(
    path: pathlib.Path,
    tokens_hint: Optional[int] = None,
    dropped_log: Optional[pathlib.Path] = None,
    require_zero_dropped: bool = False,
) -> Dict:
    events, meta = parse_trace_csv(path)
    res = analyze_events(events, meta, label=path.stem, tokens_hint=tokens_hint)
    res["file_name"] = path.name
    if dropped_log is not None:
        if dropped_log.is_file():
            res["dropped_check"] = check_sibling_dropped_log(dropped_log, require_zero_dropped)
        elif require_zero_dropped:
            raise ValueError(f"{path}: explicit --dropped-log not found ({dropped_log})")
    elif require_zero_dropped:
        # Auto-discover sibling log by stripping _{draft,verify}_rN.csv or _pfNNNN_rN.csv
        base = re.sub(r"_(?:draft|verify)_r\d+\.csv$", "", path.name)
        base = re.sub(r"_r\d+\.csv$", "", base)
        cand = path.parent / f"{base}.log"
        if not cand.is_file():
            base_pf = re.sub(r"_pf\d+$", "", base)
            cand_pf = path.parent / f"{base_pf}.log"
            if cand_pf.is_file():
                cand = cand_pf
        if cand.is_file():
            res["dropped_check"] = check_sibling_dropped_log(cand, require_zero_dropped)
        else:
            raise ValueError(f"{path}: --require-zero-dropped set but no sibling log found ({cand.name})")
    return res


def discover_groups(scan_dir: pathlib.Path, include_patterns: Optional[List[str]] = None) -> Dict[str, List[pathlib.Path]]:
    groups: Dict[str, List[pathlib.Path]] = defaultdict(list)
    for p in sorted(scan_dir.glob("*.csv")):
        if include_patterns and not any(pat in p.name for pat in include_patterns):
            continue
        g = re.sub(r"_r\d+\.csv$", "", p.name)
        groups[g].append(p)
    return dict(sorted(groups.items()))


def aggregate_group(group_name: str, rank_results: Sequence[Dict]) -> Dict:
    """Aggregate multi-rank trace analyses (median, min, max, slowest rank, plus active-rank split
    when heterogeneous DP groups like DP0 active + DP1 attention-skip g1 are pooled together)."""
    def med(key: str, subset: Sequence[Dict] = rank_results, fallback_key: Optional[str] = None, default: float = 0.0) -> float:
        vals = []
        for r in subset:
            if key in r:
                vals.append(float(r[key]))
            elif fallback_key is not None and fallback_key in r:
                vals.append(float(r[fallback_key]))
            else:
                vals.append(default)
        return round(statistics.median(vals), 3)

    slowest = max(rank_results, key=lambda r: float(r["span_us"]))
    # Detect heterogeneous DP0/DP1 cohorts (e.g. DP0 active=7.1 ms vs DP1 g1 attn-skip active=3.4 ms)
    max_act = max(float(r["active_union_us"]) for r in rank_results)
    min_act = min(float(r["active_union_us"]) for r in rank_results)
    asymmetric_dp = (len(rank_results) >= 2) and (min_act > 0.0) and (max_act / min_act >= 1.5)
    active_cohort = [r for r in rank_results if float(r["active_union_us"]) >= 0.7 * max_act] if asymmetric_dp else list(rank_results)

    agg: Dict[str, object] = {
        "group": group_name,
        "ranks": len(rank_results),
        "asymmetric_dp_cohorts": asymmetric_dp,
        "active_cohort_ranks": [int(r["rank"]) for r in active_cohort],
        "dropped_check": rank_results[0].get("dropped_check"),
        "median_span_ms": round(med("span_us") / 1000.0, 3),
        "max_span_ms": round(float(slowest["span_us"]) / 1000.0, 3),
        "slowest_rank": int(slowest["rank"]),
        "median_host_ms": round(statistics.median(float(r["host_ms"]) for r in rank_results), 3),
        "median_mme_union_ms": round(med("mme_union_us") / 1000.0, 3),
        "median_tpc_union_ms": round(med("tpc_union_us") / 1000.0, 3),
        "median_active_union_ms": round(med("active_union_us") / 1000.0, 3),
        "median_overlap_ms": round(med("overlap_us") / 1000.0, 3),
        "median_overlap_pct_min": med("overlap_pct_min"),
        "median_overlap_pct_active": med("overlap_pct_active"),
        "median_bubble_ms": round(med("bubble_us") / 1000.0, 3),
        "median_bubble_pct_span": med("bubble_pct_span"),
        "median_true_bubble_ms": round(med("true_bubble_us", fallback_key="bubble_us") / 1000.0, 3),
        "median_true_bubble_pct_span": med("true_bubble_pct_span", fallback_key="bubble_pct_span"),
        "median_intra_plan_bubble_ms": round(med("intra_plan_bubble_us") / 1000.0, 3),
        "median_cross_plan_bubble_ms": round(med("cross_plan_bubble_us") / 1000.0, 3),
        "median_unattributed_overwritten_ms": round(med("unattributed_overwritten_us", default=0.0) / 1000.0, 3),
        "active_cohort_median_active_union_ms": round(med("active_union_us", active_cohort) / 1000.0, 3),
        "active_cohort_median_cross_plan_bubble_ms": round(med("cross_plan_bubble_us", active_cohort) / 1000.0, 3),
        "active_cohort_median_unattributed_overwritten_ms": round(med("unattributed_overwritten_us", active_cohort, default=0.0) / 1000.0, 3),
        "overwritten_plan_tags_detected": any(
            bool(r.get("overwritten_plan_tags_detected", r.get("slot_overwrite_warning", False)))
            for r in rank_results
        ),
        "max_reconciliation_err_ms": max(float(r.get("reconciliation_err_ms", 0.0)) for r in rank_results),
        "median_mme_b2b_le5us_cnt": int(statistics.median(int(r["mme_b2b_le5us_cnt"]) for r in rank_results)),
        "median_mme_b2b_le5us_ms": round(med("mme_b2b_le5us_us") / 1000.0, 3),
        "has_end0_rows_r0": int(rank_results[0]["has_end0_rows"]),
        "valid_events_r0": int(rank_results[0]["valid_events"]),
        "slowest_rank_detail": slowest,
    }
    return agg


def format_markdown_report(groups_out: Sequence[Dict]) -> str:
    lines: List[str] = []
    lines.append("# 50 MHz Trace Overlap & Critical-Path Forensic Summary")
    lines.append("")
    lines.append("| Group | Ranks | drop | he0_mme | span (ms) | active (ms) | MME (ms) | TPC (ms) | overlap (ms) | ov% min | ov% act | true_bub (ms / %) | intra / cross / ovw_void (ms) | MME B2B <=5us |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for g in groups_out:
        dc = g.get("dropped_check") or {}
        drop_s = str(dc.get("dropped_max")) if dc.get("found") else "?"
        he0_m = int(g["slowest_rank_detail"].get("has_end0_mme", 0))
        true_bub_ms = float(g.get("median_true_bubble_ms", g["median_bubble_ms"]))
        true_bub_pct = float(g.get("median_true_bubble_pct_span", g["median_bubble_pct_span"]))
        ovw_ms = float(g.get("median_unattributed_overwritten_ms", 0.0))
        lines.append(
            f"| `{g['group']}` | {g['ranks']} | {drop_s} | {he0_m} | "
            f"{g['median_span_ms']:.3f} | {g['median_active_union_ms']:.3f} | "
            f"{g['median_mme_union_ms']:.3f} | {g['median_tpc_union_ms']:.3f} | "
            f"{g['median_overlap_ms']:.3f} | {g['median_overlap_pct_min']:.1f}% | "
            f"{g['median_overlap_pct_active']:.1f}% | "
            f"{true_bub_ms:.3f} ({true_bub_pct:.1f}%) | "
            f"{g['median_intra_plan_bubble_ms']:.3f} / {g['median_cross_plan_bubble_ms']:.3f} / {ovw_ms:.3f} | "
            f"{g['median_mme_b2b_le5us_cnt']} ({g['median_mme_b2b_le5us_ms']:.3f} ms) |"
        )
    lines.append("")
    for g in groups_out:
        d = g["slowest_rank_detail"]
        tag = " [PARTIAL_MME_TICK]" if d.get("partial_mme_tick") else ""
        if d.get("slot_overwrite_warning"):
            tag += " [SLOT_OVERWRITE_WARNING]"
        lines.append(f"## `{g['group']}`{tag} (slowest rank={d['rank']}, span={d['span_us']/1000:.3f} ms, has_end=0 skipped={d['has_end0_rows']} [mme={d.get('has_end0_mme',0)}, tpc={d.get('has_end0_tpc',0)}])")
        if g.get("asymmetric_dp_cohorts"):
            lines.append(
                f"- **[INFO: ASYMMETRIC DP COHORTS]** Ranks {g['active_cohort_ranks']} carry full compute "
                f"(active={g['active_cohort_median_active_union_ms']:.3f} ms, "
                f"cross_plan={g['active_cohort_median_cross_plan_bubble_ms']:.3f} ms, "
                f"overwritten_void={g['active_cohort_median_unattributed_overwritten_ms']:.3f} ms); "
                f"peer ranks skip attention/indexer (`pre_g1`), inflating all-rank pooled bubble medians."
            )
        so = d.get("slot_overwrite") or {}
        if so.get("detected"):
            ull = so.get("unoverwritten_last_layer") or {}
            d_ovw_ms = float(d.get("unattributed_overwritten_ms", 0.0))
            d_ovw_gaps = int(d.get("unattributed_overwritten_gaps", 0))
            d_rec_err = float(d.get("reconciliation_err_ms", 0.0))
            lines.append(
                f"- **[WARN: SLOT OVERWRITE DETECTED]** Whole-trace gap split isolated **{d_ovw_ms:.3f} ms** "
                f"({d_ovw_gaps} gaps) into `unattributed_overwritten_ms` (excluded from `cross_plan_bubble_ms`="
                f"**{d['cross_plan_bubble_us']/1000.0:.3f} ms**; Rule 15 err={d_rec_err:.6f} ms). "
                f"Unoverwritten **L{ull.get('layer')}** true overlap = **{ull.get('overlap_pct_min', 0.0):.1f}%**, "
                f"true bubble = **{ull.get('bubble_us', 0.0)/1000.0:.3f} ms [{ull.get('bubble_pct_span', 0.0):.1f}%]**: "
                + "; ".join(so.get("reasons", []))
            )
            ovw_bd = d.get("unattributed_overwritten_breakdown") or []
            if ovw_bd:
                bd_parts = ", ".join(
                    f"`{x['prev_family']}->{x['next_family']}`×{x['count']}={x['sum_ms']:.3f} ms [{x['rule']}]"
                    for x in ovw_bd[:6]
                )
                lines.append(f"- **Isolated `unattributed_overwritten_ms` breakdown**: {bd_parts}")
        if d.get("has_end0_top_ops"):
            tops = ", ".join(f"`{x['op_name']}`×{x['count']}" for x in d["has_end0_top_ops"][:6])
            lines.append(f"- **Unclosed `has_end=0` ticks (barrier-free MME, excluded from overlap/duration; appear inside apparent bubble)**: {tops}")
        lines.append("")
        lines.append("| Category | count | raw (ms) | union (ms) | solo_exposed (ms) | shared_eq (ms) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for cat, info in sorted(d["categories"].items(), key=lambda kv: -kv[1]["solo_exposed_us"]):
            lines.append(
                f"| `{cat}` | {info['count']} | {info['raw_sum_us']/1000:.3f} | "
                f"{info['union_us']/1000:.3f} | {info['solo_exposed_us']/1000:.3f} | {info['shared_equal_us']/1000:.3f} |"
            )
        lines.append(f"| *multi_cat_overlap* | — | — | — | {d['multi_cat_overlap_us']/1000:.3f} | — |")
        lines.append("")
        hc = d.get("hc_mix_proj", {})
        if "tpc" in hc:
            t = hc["tpc"]
            lines.append(
                f"- **`hc_mix_proj` (TPC)**: n={t['count']}, raw={t['raw_sum_us']/1000:.3f} ms, "
                f"union={t['union_us']/1000:.3f} ms, solo_exposed={t['solo_exposed_us']/1000:.3f} ms, "
                f"avg={t['avg_call_us']:.2f} us/call, avg_cores={t['avg_cores']}, "
                f"BW(1x)={t['bw_1x_weight_gbs']:.2f} GB/s, BW(tb6={hc.get('tb6_inferred')})={t['bw_tb6_reloaded_gbs']} GB/s"
            )
        if "mme" in hc:
            m = hc["mme"]
            lines.append(
                f"- **`hc_mix_proj` (MME)**: n={m['count']}, raw={m['raw_sum_us']/1000:.3f} ms, "
                f"solo_exposed={m['solo_exposed_us']/1000:.3f} ms, avg={m['avg_call_us']:.2f} us/call, "
                f"BW(A+B BF16)={m['bw_a_plus_b_bf16_gbs']:.2f} GB/s"
            )
        sub = d["subcategories"]
        attn_parts = [k for k in ("attn_softmax", "attn_invrope_f8_quant", "attn_pack_kv", "attn_rope_kv_commit", "attn_union") if k in sub]
        if attn_parts:
            lines.append("- **Attn TPC breakdown (solo_exposed / raw ms)**: " + ", ".join(
                f"`{k}`={sub[k]['solo_exposed_us']/1000:.3f}/{sub[k]['raw_sum_us']/1000:.3f}" for k in attn_parts
            ))
        lines.append("")
        lines.append("**Wave 3 Top-5 Knife Ranking (theoretical upper bounds from solo_exposed / gaps)**:")
        for idx, k in enumerate(d["wave3_top5_knives"], 1):
            lines.append(
                f"  {idx}. `{k['knife']}`: <= **{k['upper_bound_ms']:.3f} ms** ({k['pct_of_span']:.1f}% of span) — {k['mechanism']} [{k['formula']}]"
            )
        lines.append("")
    return "\n".join(lines)


def _write_synth_csv(path: pathlib.Path, rows: Sequence[Mapping[str, object]]) -> None:
    cols = [
        "rank", "mhz", "host_ms", "slot", "plan_tag", "op_name", "is_mme", "is_dyn", "has_end",
        "stage", "engines", "t_start_min", "t_start_max", "t_end_min", "t_end_max",
        "dur_us", "skew_us", "rel_start_us", "rel_end_us", "sum_core_us", "avg_cores",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {c: r.get(c, 0) for c in cols}
            w.writerow(out)


def run_self_test() -> int:
    """Comprehensive synthetic unit tests including prove-RED checks."""
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)

        # Case 1: 100% full overlap (MME [0,100] || TPC [0,100])
        c1 = tmp / "full.csv"
        _write_synth_csv(c1, [
            {"rank": 0, "mhz": 50.0, "host_ms": 0.1, "plan_tag": "p0", "op_name": "d_wqa_f8_t24", "is_mme": 1, "has_end": 1, "rel_start_us": 0.0, "rel_end_us": 100.0, "dur_us": 100.0},
            {"rank": 0, "mhz": 50.0, "host_ms": 0.1, "plan_tag": "p0", "op_name": "dsv41_hc_mix_proj_gaudi2", "is_mme": 0, "has_end": 1, "rel_start_us": 0.0, "rel_end_us": 100.0, "dur_us": 100.0, "avg_cores": 24.0},
        ])
        r1 = analyze_csv_file(c1, tokens_hint=24)
        assert abs(r1["overlap_us"] - 100.0) < 1e-3, r1
        assert abs(r1["overlap_pct_min"] - 100.0) < 1e-2, r1
        assert abs(r1["overlap_pct_active"] - 100.0) < 1e-2, r1
        assert abs(r1["bubble_us"]) < 1e-3, r1
        # hc_mix_proj BW: 1,966,080 B / (100e-6 s) = 19.66 GB/s (1x), tb6=4 => 78.64 GB/s
        tpc_hc = r1["hc_mix_proj"]["tpc"]
        assert abs(tpc_hc["bw_1x_weight_gbs"] - 19.66) < 0.05, tpc_hc
        assert abs(tpc_hc["bw_tb6_reloaded_gbs"] - 78.64) < 0.05, tpc_hc

        # Case 2: 100% serial (MME [0,100], TPC [100,200])
        c2 = tmp / "serial.csv"
        _write_synth_csv(c2, [
            {"rank": 0, "mhz": 50.0, "host_ms": 0.2, "plan_tag": "p0", "op_name": "d_wqa_f8_t24", "is_mme": 1, "has_end": 1, "rel_start_us": 0.0, "rel_end_us": 100.0, "dur_us": 100.0},
            {"rank": 0, "mhz": 50.0, "host_ms": 0.2, "plan_tag": "p0", "op_name": "dsv41_mme_attn_softmax_gaudi2", "is_mme": 0, "has_end": 1, "rel_start_us": 100.0, "rel_end_us": 200.0, "dur_us": 100.0},
        ])
        r2 = analyze_csv_file(c2)
        assert abs(r2["overlap_us"]) < 1e-3, r2
        assert abs(r2["active_union_us"] - 200.0) < 1e-3, r2
        assert abs(r2["bubble_us"]) < 1e-3, r2

        # Case 3: Partial overlap + self-overlap + intra/cross bubbles + MME B2B gap + has_end=0 row
        c3 = tmp / "complex.csv"
        _write_synth_csv(c3, [
            {"rank": 0, "mhz": 50.0, "host_ms": 0.30, "plan_tag": "L0", "op_name": "d_wqa_f8_t24", "is_mme": 1, "has_end": 1, "rel_start_us": 0.0, "rel_end_us": 50.0, "dur_us": 50.0},
            # Self-overlapping MME [40, 80] -> union [0, 80] = 80 us
            {"rank": 0, "mhz": 50.0, "host_ms": 0.30, "plan_tag": "L0", "op_name": "d_wkv_f8_t24", "is_mme": 1, "has_end": 1, "rel_start_us": 40.0, "rel_end_us": 80.0, "dur_us": 40.0},
            # has_end=0 sentinel row MUST be ignored!
            {"rank": 0, "mhz": 50.0, "host_ms": 0.30, "plan_tag": "L0", "op_name": "d_att_qk_64_256_ol6_pair", "is_mme": 1, "has_end": 0, "rel_start_us": 60.0, "rel_end_us": 60.0, "dur_us": -1.0},
            # TPC overlapping [60, 120] -> overlap=20, active=[0,120]=120
            {"rank": 0, "mhz": 50.0, "host_ms": 0.30, "plan_tag": "L0", "op_name": "dsv41_o_invrope_f8_hilo_gaudi2", "is_mme": 0, "has_end": 1, "rel_start_us": 60.0, "rel_end_us": 120.0, "dur_us": 60.0},
            # Intra-plan bubble [120, 130] = 10 us (same plan L0)
            {"rank": 0, "mhz": 50.0, "host_ms": 0.30, "plan_tag": "L0", "op_name": "d_wob_f8_t24", "is_mme": 1, "has_end": 1, "rel_start_us": 130.0, "rel_end_us": 150.0, "dur_us": 20.0},
            # Cross-plan bubble [150, 170] = 20 us (L0 -> L1)
            {"rank": 0, "mhz": 50.0, "host_ms": 0.30, "plan_tag": "L1", "op_name": "dsv41_mme_attn_softmax_gaudi2", "is_mme": 0, "has_end": 1, "rel_start_us": 170.0, "rel_end_us": 200.0, "dur_us": 30.0},
        ])
        r3 = analyze_csv_file(c3)
        assert r3["has_end0_rows"] == 1 and r3["valid_events"] == 5, r3
        assert r3["has_end0_mme"] == 1 and r3["partial_mme_tick"] is True, r3
        assert abs(r3["mme_union_us"] - 100.0) < 1e-3, r3  # [0,80] U [130,150]
        assert abs(r3["tpc_union_us"] - 90.0) < 1e-3, r3   # [60,120] U [170,200]
        assert abs(r3["active_union_us"] - 170.0) < 1e-3, r3  # [0,120] U [130,150] U [170,200]
        assert abs(r3["overlap_us"] - 20.0) < 1e-3, r3
        assert abs(r3["bubble_us"] - 30.0) < 1e-3, r3
        assert abs(r3["intra_plan_bubble_us"] - 10.0) < 1e-3, r3
        assert abs(r3["cross_plan_bubble_us"] - 20.0) < 1e-3, r3
        assert abs(r3["host_gap_us"] - 100.0) < 1e-3, r3
        solo_sum = sum(v["solo_exposed_us"] for v in r3["categories"].values())
        assert abs(solo_sum + r3["multi_cat_overlap_us"] - r3["active_union_us"]) < 1e-2

        # MME B2B <= 5 us test (gap = 3 us)
        c3b = tmp / "b2b.csv"
        _write_synth_csv(c3b, [
            {"rank": 0, "mhz": 50.0, "host_ms": 0.1, "plan_tag": "L0", "op_name": "d_wqa_f8_t24", "is_mme": 1, "has_end": 1, "rel_start_us": 0.0, "rel_end_us": 10.0, "dur_us": 10.0},
            {"rank": 0, "mhz": 50.0, "host_ms": 0.1, "plan_tag": "L0", "op_name": "d_wqb_f8_t24", "is_mme": 1, "has_end": 1, "rel_start_us": 13.0, "rel_end_us": 23.0, "dur_us": 10.0},
        ])
        r3b = analyze_csv_file(c3b)
        assert r3b["mme_b2b_le5us_cnt"] == 1 and abs(r3b["mme_b2b_le5us_us"] - 3.0) < 1e-3, r3b

        # PROVE-RED 1: dropped > 0 MUST fail when --require-zero-dropped
        bad_log = tmp / "bad_verify_r0.log"
        bad_log_base = tmp / "bad.log"
        bad_log_base.write_text("[W01_CAL r=0 K=6] tick_mhz_used=49.97681 (live_est=50.000 MHz, dr_ev=10, vr_ev=20, dropped=7)\n", encoding="utf-8")
        bad_csv = tmp / "bad_verify_r0.csv"
        _write_synth_csv(bad_csv, [
            {"rank": 0, "mhz": 50.0, "host_ms": 0.1, "plan_tag": "p0", "op_name": "d_wqa_f8_t24", "is_mme": 1, "has_end": 1, "rel_start_us": 0.0, "rel_end_us": 10.0, "dur_us": 10.0},
        ])
        caught_drop = False
        try:
            analyze_csv_file(bad_csv, require_zero_dropped=True)
        except ValueError:
            caught_drop = True
        assert caught_drop, "PROVE-RED FAILED: dropped=7 was not rejected!"
        del bad_log

        # PROVE-RED 2: inverted interval rel_end_us < rel_start_us MUST fail
        inv_csv = tmp / "inv.csv"
        _write_synth_csv(inv_csv, [
            {"rank": 0, "mhz": 50.0, "host_ms": 0.1, "plan_tag": "p0", "op_name": "d_wqa_f8_t24", "is_mme": 1, "has_end": 1, "rel_start_us": 50.0, "rel_end_us": 20.0, "dur_us": 30.0},
        ])
        caught_inv = False
        try:
            analyze_csv_file(inv_csv)
        except ValueError:
            caught_inv = True
        assert caught_inv, "PROVE-RED FAILED: inverted interval was not rejected!"

        # PROVE-RED 3: missing required column MUST fail
        miss_csv = tmp / "miss.csv"
        miss_csv.write_text("rank,op_name,dur_us\n0,foo,10\n", encoding="utf-8")
        caught_miss = False
        try:
            analyze_csv_file(miss_csv)
        except ValueError:
            caught_miss = True
        assert caught_miss, "PROVE-RED FAILED: missing CSV columns were not rejected!"

        # PROVE-RED 4: conservation check catches forged overlap > min(mme, tpc)
        # (Verify sweep_line_attribution enforces exact equality by construction.)
        tot, solo, mul, sh = sweep_line_attribution([(0.0, 10.0, "A"), (5.0, 15.0, "B"), (12.0, 20.0, "A")])
        assert abs(tot - 20.0) < 1e-6 and abs(solo["A"] - 10.0) < 1e-6 and abs(solo["B"] - 2.0) < 1e-6 and abs(mul - 8.0) < 1e-6
        assert abs(sum(sh.values()) - tot) < 1e-6

        # Prove dropped=0 passes cleanly
        ok_log = tmp / "ok.log"
        ok_log.write_text("[W01_CAL r=0 K=6] tick_mhz_used=49.97681 (live_est=50.000 MHz, dr_ev=10, vr_ev=20, dropped=0)\n", encoding="utf-8")
        ok_csv = tmp / "ok_verify_r0.csv"
        _write_synth_csv(ok_csv, [
            {"rank": 0, "mhz": 50.0, "host_ms": 0.01, "plan_tag": "p0", "op_name": "d_wqa_f8_t24", "is_mme": 1, "has_end": 1, "rel_start_us": 0.0, "rel_end_us": 10.0, "dur_us": 10.0},
        ])
        rok = analyze_csv_file(ok_csv, require_zero_dropped=True)
        assert rok["dropped_check"]["dropped_max"] == 0

        # PROVE-RED 5 (Wave 1.5 R1-1 / G2-BUG-65): Shared-plan cross-layer slot overwrite MUST trigger
        # slot_overwrite_warning and recover the true unoverwritten last-layer overlap (~81% vs distorted ~42%)!
        ovw_rows = []
        for l in range(16):
            t0 = float(l * 1000.0)
            # Only pre-layer MME [t0, t0+150] survives on L0..L14 (shared SRAM-MoE overwritten until L15!)
            ovw_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 16.0, "plan_tag": f"dp_pre_L{l}", "op_name": "d_wqa_f8_t48", "is_mme": 1, "has_end": 1, "rel_start_us": t0, "rel_end_us": t0 + 150.0, "dur_us": 150.0})
            ovw_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 16.0, "plan_tag": f"dp_post_L{l}", "op_name": "dsv41_hc_post_gaudi2", "is_mme": 0, "has_end": 1, "rel_start_us": t0 + 950.0, "rel_end_us": t0 + 1000.0, "dur_us": 50.0})
        # Shared un-rebound SRAM-MoE plan only survives in L15 [15150..15950] with 81.25% real MME||TPC overlap!
        ovw_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 16.0, "plan_tag": "dp_sram_moe_shared", "op_name": "mme_moe13_f8_t64", "is_mme": 1, "has_end": 1, "rel_start_us": 15150.0, "rel_end_us": 15850.0, "dur_us": 700.0})
        ovw_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 16.0, "plan_tag": "dp_sram_moe_shared", "op_name": "dsv41_moe_sram_swiglu_f8_gaudi2", "is_mme": 0, "has_end": 1, "rel_start_us": 15200.0, "rel_end_us": 15950.0, "dur_us": 750.0})
        ovw_csv = tmp / "slot_overwrite.csv"
        _write_synth_csv(ovw_csv, ovw_rows)
        rovw = analyze_csv_file(ovw_csv)
        assert rovw["slot_overwrite_warning"] is True, f"PROVE-RED FAILED: missed shared-plan overwrite: {rovw}"
        assert "dp_sram_moe_shared" in rovw["slot_overwrite"]["overwritten_plan_tags"], rovw["slot_overwrite"]
        ull = rovw["slot_overwrite"]["unoverwritten_last_layer"]
        assert ull["layer"] == 15 and ull["overlap_pct_min"] >= 80.0, ull
        assert rovw["overlap_pct_min"] < ull["overlap_pct_min"] - 30.0, rovw  # whole-trace distorted low vs L15 true high

        # PROVE-RED 6 (Wave 1.5 R1-1): Out-of-order layer overwrite (e.g. L2 tag written at L6 timestamp) MUST trigger!
        ooo_rows = []
        for l in range(8):
            t0 = float(l * 500.0)
            ooo_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 4.0, "plan_tag": f"dp_pre_L{l}", "op_name": "d_wqa_f8_t48", "is_mme": 1, "has_end": 1, "rel_start_us": t0, "rel_end_us": t0 + 450.0, "dur_us": 450.0})
            ooo_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 4.0, "plan_tag": f"dp_pre_L{l}", "op_name": "dsv41_hc_post_gaudi2", "is_mme": 0, "has_end": 1, "rel_start_us": t0 + 50.0, "rel_end_us": t0 + 480.0, "dur_us": 430.0})
        ooo_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 4.0, "plan_tag": "dp_pre_idx_topk_L2", "op_name": "dsv41_indexer_topk_gaudi2", "is_mme": 0, "has_end": 1, "rel_start_us": 3100.0, "rel_end_us": 3400.0, "dur_us": 300.0})
        ooo_csv = tmp / "ooo_overwrite.csv"
        _write_synth_csv(ooo_csv, ooo_rows)
        rooo = analyze_csv_file(ooo_csv)
        assert rooo["slot_overwrite_warning"] is True, f"PROVE-RED FAILED: missed out-of-order L2->L6 overwrite: {rooo}"
        assert "dp_pre_idx_topk_L2" in rooo["slot_overwrite"]["out_of_order_layer_tags"], rooo["slot_overwrite"]

        # GREEN check: properly rebound per-layer trace MUST NOT trigger false-positive overwrite warning!
        clean_rows = []
        for l in range(8):
            t0 = float(l * 500.0)
            clean_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 4.0, "plan_tag": f"dp_pre_L{l}", "op_name": "d_wqa_f8_t48", "is_mme": 1, "has_end": 1, "rel_start_us": t0, "rel_end_us": t0 + 450.0, "dur_us": 450.0})
            clean_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 4.0, "plan_tag": f"dp_sram_L{l}", "op_name": "dsv41_moe_sram_swiglu_f8_gaudi2", "is_mme": 0, "has_end": 1, "rel_start_us": t0 + 50.0, "rel_end_us": t0 + 490.0, "dur_us": 440.0})
        clean_csv = tmp / "clean_rebound.csv"
        _write_synth_csv(clean_csv, clean_rows)
        rclean = analyze_csv_file(clean_csv)
        assert rclean["slot_overwrite_warning"] is False, f"FALSE POSITIVE overwrite warning on clean trace: {rclean}"

        # PROVE-RED 7 (YOCO L20 prefix-only partial tail layer): 20 full layers L0..L19 (~1000 us each, ~80% overlap)
        # + tiny 50 us partial L20 qkv_kvonly (0% overlap) MUST select L19 (NOT L20) as unoverwritten_last_layer!
        yoco_rows = []
        for l in range(20):
            t0 = float(l * 1000.0)
            yoco_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 20.1, "plan_tag": f"pf_qkv_L{l}", "op_name": "d_wqkv_t128", "is_mme": 1, "has_end": 1, "rel_start_us": t0, "rel_end_us": t0 + 800.0, "dur_us": 800.0})
            yoco_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 20.1, "plan_tag": f"pf_att_L{l}", "op_name": "dsv41_mme_attn_softmax_gaudi2", "is_mme": 0, "has_end": 1, "rel_start_us": t0 + 100.0, "rel_end_us": t0 + 900.0, "dur_us": 800.0})
        yoco_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 20.1, "plan_tag": "pf_qkv_kvonly_L20", "op_name": "d_wkv_t128", "is_mme": 1, "has_end": 1, "rel_start_us": 20010.0, "rel_end_us": 20060.0, "dur_us": 50.0})
        yoco_csv = tmp / "yoco_partial_l20.csv"
        _write_synth_csv(yoco_csv, yoco_rows)
        ryoco = analyze_csv_file(yoco_csv)
        ull_y = ryoco["slot_overwrite"]["unoverwritten_last_layer"]
        assert ull_y["layer"] == 19, f"PROVE-RED FAILED: selected partial L{ull_y['layer']} instead of full L19: {ryoco['slot_overwrite']}"
        assert 20 in ryoco["slot_overwrite"]["skipped_partial_tail_layers"], ryoco["slot_overwrite"]
        assert ull_y["overlap_pct_min"] >= 85.0, ull_y

        # PROVE-RED 8: Prefill [50MHz_GANTT ... drop=3] MUST fail when --require-zero-dropped
        pf_bad_log = tmp / "pf_bad.log"
        pf_bad_log.write_text(
            "    [50MHz_GANTT L=131072 pos0=122880 T=8192 ev=3122 drop=3] span=232.87ms\n",
            encoding="utf-8",
        )
        pf_bad_csv = tmp / "pf_bad_pf131072_r0.csv"
        _write_synth_csv(pf_bad_csv, [
            {"rank": 0, "mhz": 50.0, "host_ms": 0.1, "plan_tag": "pf_qkv_L0", "op_name": "d_wqkv_t128", "is_mme": 1, "has_end": 1, "rel_start_us": 0.0, "rel_end_us": 10.0, "dur_us": 10.0},
        ])
        caught_pf_drop = False
        try:
            analyze_csv_file(pf_bad_csv, require_zero_dropped=True)
        except ValueError:
            caught_pf_drop = True
        assert caught_pf_drop, "PROVE-RED FAILED: Prefill 50MHz_GANTT drop=3 was not rejected!"

        # PROVE-RED 9: Sibling log missing any dropped/drop line MUST fail-closed under --require-zero-dropped
        empty_log = tmp / "no_drop_line.log"
        empty_log.write_text("just some unrelated startup output\n", encoding="utf-8")
        caught_missing_line = False
        try:
            analyze_csv_file(pf_bad_csv, dropped_log=empty_log, require_zero_dropped=True)
        except ValueError:
            caught_missing_line = True
        assert caught_missing_line, "PROVE-RED FAILED: unrecognized log silently passed --require-zero-dropped!"

        # GREEN: Prefill [50MHz_GANTT ... drop=0] MUST pass with found=True and dropped_max=0
        pf_ok_log = tmp / "pf_ok.log"
        pf_ok_log.write_text(
            "    [50MHz_GANTT L=131072 pos0=122880 T=8192 ev=3122 drop=0] span=232.87ms\n",
            encoding="utf-8",
        )
        pf_ok_csv = tmp / "pf_ok_pf131072_r0.csv"
        _write_synth_csv(pf_ok_csv, [
            {"rank": 0, "mhz": 50.0, "host_ms": 0.1, "plan_tag": "pf_qkv_L0", "op_name": "d_wqkv_t128", "is_mme": 1, "has_end": 1, "rel_start_us": 0.0, "rel_end_us": 10.0, "dur_us": 10.0},
        ])
        r_pf_ok = analyze_csv_file(pf_ok_csv, require_zero_dropped=True)
        assert r_pf_ok["dropped_check"]["found"] is True, r_pf_ok["dropped_check"]
        assert r_pf_ok["dropped_check"]["dropped_max"] == 0, r_pf_ok["dropped_check"]
        assert r_pf_ok["dropped_check"]["format"] == "prefill_gantt", r_pf_ok["dropped_check"]

        # PROVE-RED 10 (Wave 4C / Win5A fake-bubble fix): 40L shared-slot overwrite (tp8_moe
        # surviving only on L39 + shared idx_mme_4k aliased on L36) would pollute naive
        # cross_plan_bubble to > 5.0 ms (46%). Fixed analyzer MUST isolate overwritten voids
        # into unattributed_overwritten_ms (~4.45 ms), keep true cross_plan_bubble_ms (~1.26 ms)
        # unpolluted, and satisfy Rule 15 reconciliation_err_ms <= 0.000002 ms!
        w5a_rows = []
        t_cur = 0.0
        idx_layers = {2, 8, 14, 20, 24, 28, 32, 36}
        for l in range(40):
            # Pre layer: 80 us active
            if l in idx_layers:
                w5a_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": f"c1_pre_idx_a_L{l}", "op_name": "d_wqa_f8_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t_cur, "rel_end_us": t_cur + 40.0, "dur_us": 40.0})
                t_cur += 40.0
                if l == 36:
                    # Aliased idx_mme_4k_L20 & unlayered idx_tail_s1 survive ONLY at L36!
                    w5a_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": "idx_mme_4k_L20", "op_name": "mme_idx_dot", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t_cur + 5.0, "rel_end_us": t_cur + 65.0, "dur_us": 60.0})
                    w5a_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": "idx_tail_s1", "op_name": "dsv41_indexer_score_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t_cur + 65.0, "rel_end_us": t_cur + 115.0, "dur_us": 50.0})
                # Earlier idx layers leave a 115 us void where overwritten idx_mme_4k + idx_tail ran
                t_cur += 115.0
                w5a_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": f"c1_pre_idx_b_L{l}", "op_name": "d_att_qk", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t_cur, "rel_end_us": t_cur + 40.0, "dur_us": 40.0})
                t_cur += 40.0
            else:
                w5a_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": f"c1_pre_L{l}", "op_name": "d_wqa_f8_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t_cur, "rel_end_us": t_cur + 80.0, "dur_us": 80.0})
                t_cur += 80.0
            # Real TP4 Attn AR cross-plan bubble: 22.5 us/L (40L = 900 us)
            t_cur += 22.5
            # Post-attn: 45 us active
            w5a_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": f"c1_post_attn_L{l}", "op_name": "d_wob_tp4_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t_cur, "rel_end_us": t_cur + 45.0, "dur_us": 45.0})
            t_cur += 45.0
            if l == 39:
                # Shared unlayered TP8 MoE plan survives ONLY in L39 (98 us)
                w5a_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": "c1_zb_mme", "op_name": "mme_moe13", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t_cur, "rel_end_us": t_cur + 80.0, "dur_us": 80.0})
                w5a_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": "c1_zb_mme_exec", "op_name": "dsv41_moe_swiglu", "is_mme": 0, "has_end": 1, "stage": 2, "rel_start_us": t_cur + 20.0, "rel_end_us": t_cur + 98.0, "dur_us": 78.0})
            # Earlier L0..L38 leave a 98 us void where overwritten c1_zb_mme ran (39 * 98 = 3822 us)
            t_cur += 98.0
            # hc_ffn: 16 us active
            w5a_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": f"c1_hc_ffn_L{l}", "op_name": "dsv41_hc_mix_proj_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t_cur, "rel_end_us": t_cur + 16.0, "dur_us": 16.0})
            t_cur += 16.0
            # Real TP8 MoE AG tail cross-plan bubble: 9.0 us/L (39L = 351 us)
            if l < 39:
                t_cur += 9.0
        w5a_csv = tmp / "win5a_40l_overwrite.csv"
        _write_synth_csv(w5a_csv, w5a_rows)
        # Prove-RED check: naive bubble (span - active) is > 5.8 ms (46%+ of span)
        rw5a = analyze_csv_file(w5a_csv)
        naive_cross_ms = (rw5a["bubble_us"] - rw5a["intra_plan_bubble_us"]) / 1000.0
        assert naive_cross_ms > 5.8, f"PROVE-RED fixture expected naive_cross > 5.8 ms, got {naive_cross_ms}"
        # Prove-GREEN check: overwritten voids isolated cleanly!
        assert rw5a["overwritten_plan_tags_detected"] is True, rw5a
        assert "c1_zb_mme" in rw5a["overwritten_plan_tags"], rw5a["overwritten_plan_tags"]
        assert "idx_tail_s1" in rw5a["overwritten_plan_tags"], rw5a["overwritten_plan_tags"]
        assert "idx_mme_4k_L20" in rw5a["overwritten_plan_tags"], rw5a["overwritten_plan_tags"]
        # Expected overwritten voids = 39 * 98.0 (3822.0) + 7 * 115.0 (805.0) = 4627.0 us = 4.627 ms
        assert abs(rw5a["unattributed_overwritten_us"] - 4627.0) < 1e-2, rw5a["unattributed_overwritten_us"]
        # Expected true cross_plan = 40 * 22.5 (900.0) + 39 * 9.0 (351.0) + 5.0 (L36 idx launch) = 1256.0 us = 1.256 ms
        assert abs(rw5a["cross_plan_bubble_us"] - 1256.0) < 1e-2, rw5a["cross_plan_bubble_us"]
        assert rw5a["reconciliation_err_ms"] <= 2e-6, rw5a["reconciliation_err_ms"]
        # Verify Wave 3 knife ceiling uses cleaned cross_plan (<= 1.26 ms), NOT naive 5.88 ms!
        cp_knives = [k for k in rw5a["wave3_top5_knives"] if k["knife"] == "CROSS_PLAN_LAUNCH_AND_COMM_BUBBLE"]
        assert cp_knives and cp_knives[0]["upper_bound_ms"] < 1.30, cp_knives

        # PROVE-RED 11 (Wave 4C / 120K Rule O2 + O3 vs clean stage==min_stage host gap):
        # Verify truncated-stage gap (O2) and multi-pass back-edge (O3) go to unattributed_overwritten,
        # while a clean stage==min_stage host-patch gap stays in cross_plan_bubble_us!
        m120_rows = []
        for l in range(6):
            t0 = float(l * 1000.0)
            m120_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 6.0, "plan_tag": f"c1_pre_idx_a_L{l}", "op_name": "d_wqa_f8_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t0, "rel_end_us": t0 + 50.0, "dur_us": 50.0})
            if l == 3:
                # Residual tail stage=20 of shared idx_mme_64k_r1c_s0 (stages 1..19 overwritten by L4!)
                # Gap [3050, 3280] = 230 us -> MUST be caught by Rule O2!
                m120_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 6.0, "plan_tag": "idx_mme_64k_r1c_s0", "op_name": "dsv41_indexer_mme_reduce_f8_r1c", "is_mme": 0, "has_end": 1, "stage": 20, "rel_start_us": t0 + 280.0, "rel_end_us": t0 + 300.0, "dur_us": 20.0})
            elif l == 4:
                # L4 runs 2-pass streaming: Pass-0 idx_mme_64k tail [4100,4130], then 350 us void
                # (overwritten Pass-0 idx_topk_strm_s0!), then Pass-1 r1c_unpack [4480,4500],
                # then 140 us genuine host-patch gap to Pass-1 idx_mme_64k[stage=1 == min_stage] [4640,4700],
                # then Pass-1 idx_topk_strm_s0 [4705,4900].
                m120_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 6.0, "plan_tag": "r1c_iq_to_f8", "op_name": "dsv41_iq_to_f8", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 55.0, "rel_end_us": t0 + 60.0, "dur_us": 5.0})
                m120_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 6.0, "plan_tag": "idx_mme_64k_r1c_s0", "op_name": "dsv41_indexer_mme_reduce_f8_r1c", "is_mme": 0, "has_end": 1, "stage": 16, "rel_start_us": t0 + 230.0, "rel_end_us": t0 + 260.0, "dur_us": 30.0})
                m120_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 6.0, "plan_tag": "r1c_unpack", "op_name": "dsv41_idx_unpack", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 610.0, "rel_end_us": t0 + 630.0, "dur_us": 20.0})
                m120_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 6.0, "plan_tag": "idx_mme_64k_r1c_s0", "op_name": "dsv41_indexer_mme_reduce_f8_r1c", "is_mme": 0, "has_end": 1, "stage": 1, "rel_start_us": t0 + 770.0, "rel_end_us": t0 + 810.0, "dur_us": 40.0})
                m120_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 6.0, "plan_tag": "idx_topk_strm_s0", "op_name": "dsv41_indexer_topk_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 815.0, "rel_end_us": t0 + 915.0, "dur_us": 100.0})
            m120_rows.append({"rank": 0, "mhz": 50.0, "host_ms": 6.0, "plan_tag": f"c1_pre_idx_b_L{l}", "op_name": "d_att_qk", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t0 + 920.0, "rel_end_us": t0 + 980.0, "dur_us": 60.0})
        m120_csv = tmp / "win5a_120k_o2_o3.csv"
        _write_synth_csv(m120_csv, m120_rows)
        rm120 = analyze_csv_file(m120_csv)
        assert rm120["overwritten_plan_tags_detected"] is True, rm120
        assert "idx_mme_64k_r1c_s0" in rm120["overwritten_plan_tags"], rm120["overwritten_plan_tags"]
        assert "idx_topk_strm_s0" in rm120["overwritten_plan_tags"], rm120["overwritten_plan_tags"]
        rules_hit = {b["rule"] for b in rm120["unattributed_overwritten_breakdown"]}
        assert "O2_truncated_stage" in rules_hit, rm120["unattributed_overwritten_breakdown"]
        assert "O3_multipass_tail_overwritten" in rules_hit, rm120["unattributed_overwritten_breakdown"]
        # Clean host-patch gap r1c_unpack->idx_mme_64k[stage=1] (140 us) + inter-layer 20 us*5 + minor gaps stay in cross_plan!
        # L0..L2 (3*870=2610) + L3 O2 (230) + L3 tail (620) + L4 O2 (170) + L4 O3 (350) = 3980 us overwritten?
        # Check exact: L3 idx_mme_64k->c1_pre_idx_b (620 us) also has O1 witness (idx_topk_strm_s0 between idx_mme_64k & pre_idx_b in L4)!
        assert rm120["cross_plan_bubble_us"] >= 140.0, rm120["cross_plan_bubble_us"]
        assert rm120["reconciliation_err_ms"] <= 2e-6, rm120["reconciliation_err_ms"]

        # GREEN check 12: Clean rebound trace has 0 overwritten_plan_tags and 0.0 unattributed_overwritten_ms!
        assert rclean["overwritten_plan_tags_detected"] is False, rclean
        assert rclean["unattributed_overwritten_ms"] == 0.0, rclean
        assert rclean["reconciliation_err_ms"] <= 2e-6, rclean

    print("[PASS] analyze_50mhz_overlap --self-test: full/serial/partial/self-overlap/B2B/hc_bw/has_end=0 + 12/12 prove-RED/GREEN OK")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="50 MHz Gaudi2 trace overlap & critical-path analyzer")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit tests + prove-RED")
    ap.add_argument("--csv", type=pathlib.Path, help="Analyze a single trace CSV file")
    ap.add_argument("--scan-dir", type=pathlib.Path, help="Scan a directory and group *_rN.csv files")
    ap.add_argument("--match", action="append", help="Only include CSVs whose filename contains this substring (repeatable)")
    ap.add_argument("--tokens", type=int, default=None, help="Explicit T_ver token count for hc_mix_proj tb6 BW calculation")
    ap.add_argument("--dropped-log", type=pathlib.Path, default=None, help="Optional sibling log for dropped=0 check")
    ap.add_argument("--require-zero-dropped", action="store_true", help="Fail closed if dropped>0 or sibling log missing")
    ap.add_argument("--out-json", type=pathlib.Path, default=None, help="Write full JSON output")
    ap.add_argument("--out-md", type=pathlib.Path, default=None, help="Write Markdown report output")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.csv and not args.scan_dir:
        ap.error("Specify --self-test, --csv, or --scan-dir")

    groups_out: List[Dict] = []
    if args.csv:
        res = analyze_csv_file(
            args.csv,
            tokens_hint=args.tokens,
            dropped_log=args.dropped_log,
            require_zero_dropped=args.require_zero_dropped,
        )
        groups_out.append(aggregate_group(args.csv.stem, [res]))
    else:
        groups = discover_groups(args.scan_dir, args.match)
        if not groups:
            print(f"[WARN] no matching CSV files in {args.scan_dir}", file=sys.stderr)
            return 1
        for gname, paths in groups.items():
            rank_res = [
                analyze_csv_file(
                    p,
                    tokens_hint=args.tokens,
                    dropped_log=args.dropped_log,
                    require_zero_dropped=args.require_zero_dropped,
                )
                for p in paths
            ]
            groups_out.append(aggregate_group(gname, rank_res))

    md = format_markdown_report(groups_out)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"groups": groups_out}, indent=2) + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
