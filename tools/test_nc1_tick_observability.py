#!/usr/bin/env python3
"""NC-1 CPU unit tests: 50 MHz DEVICE_TICK observability (Items 3 & 4).

Deterministic, stdlib-only tests that pin the *exact* hand-computed geometry of
synthetic step timelines across both tick-CSV consumers:

  * ``tools/g2m_pareto_harness.py`` -- ``parse_tick_csv_text`` (Item 3):
    per-row ``sum_core_us`` / ``avg_cores`` accounting exposed as
    ``has_core_metrics``, ``tpc_avg_cores``, ``mme_avg_cores``,
    ``ops_avg_cores``, ``ops_alone_ms`` and ``gap_stats``
    (``count`` / ``mean`` / ``max`` / nearest-rank ``p95``).
  * ``tools/perf_atlas.py`` -- ``_parse_tick_csv`` / ``diagnose`` (Item 4):
    modern ``t_start_min`` / ``t_end_max`` (and prefill ``L,pos0,chunk_T``)
    schema support, TRUE per-op union instead of the naive summed duration, the
    same core-metric and gap-stat fields, while the legacy ``ts_tick`` /
    ``dur_tick`` schema and the empty / invalid-header ``ValueError`` contract
    keep working.

Main fixture timeline (mhz = 50.0, host_ms = 1.0, rank = 0; 1 us = 50 ticks):

    t (us)     0        100  150      200      220     320   380  430  440 490
    idx_score  [0,100] + [50,150]      -> union [0,150] = 150 us (naive sum 200 us)
    mqa_qk                     [100,200]                (MME)
    layernorm                             [220,320]     (TPC, single core)
    rmsnorm                                        [380,430]  (TPC, 8 cores, no op family)
    lmhead                                                   [440,490] (MME, 1 core)
    gaps                            20 us |        60 us |      10 us

    merged busy intervals: [0,200] [220,320] [380,430] [440,490]
    span    = 490 us = 0.490 ms      active = 200 + 100 + 50 + 50 = 400 us = 0.400 ms
    mme     = [100,200] + [440,490]  = 150 us = 0.150 ms
    tpc     = [0,150] + [220,320] + [380,430] = 300 us = 0.300 ms
    overlap = 0.150 + 0.300 - 0.400  = 0.050 ms
    tpc_avg_cores = (1200 + 1200 + 100 + 400) / 300 = 2900 / 300 = 9.667
    mme_avg_cores = (200 + 50) / 150                = 250 / 150  = 1.667
    idx_score avg_cores = (1200 + 1200) / 150       = 2400 / 150 = 16.0
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile
import unittest
from typing import Any, Sequence

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent


def load_module(name: str, filename: str) -> Any:
    """Load a repo tool by explicit path (never relies on sys.path ordering)."""
    spec = importlib.util.spec_from_file_location(name, TOOLS_DIR / filename)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot load {filename} from {TOOLS_DIR}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


harness = load_module("g2m_pareto_harness", "g2m_pareto_harness.py")
atlas = load_module("perf_atlas", "perf_atlas.py")


# ---------------------------------------------------------------------------
# CSV schema fixtures
# ---------------------------------------------------------------------------

# 19-column decode header emitted today by apps/g2m_mistral5_test.cpp and
# apps/g2m_dsv41_test.cpp.
DECODE_HEADER_LEGACY = (
    "rank,mhz,host_ms,slot,plan_tag,op_name,is_mme,is_dyn,has_end,stage,engines,"
    "t_start_min,t_start_max,t_end_min,t_end_max,dur_us,skew_us,rel_start_us,rel_end_us"
)
CORE_COLUMNS = "sum_core_us,avg_cores"
DECODE_HEADER_NEW = DECODE_HEADER_LEGACY + "," + CORE_COLUMNS

# Prefill CSV emitted by apps/g2m_dsv41_test.cpp (--profile-tick-out ..._pf<L>_r<rank>).
PREFILL_HEADER_NEW = (
    "rank,L,pos0,chunk_T,mhz,host_ms,slot,plan_tag,op_name,is_mme,is_dyn,has_end,stage,engines,"
    "t_start_min,t_start_max,t_end_min,t_end_max,dur_us,skew_us,rel_start_us,rel_end_us,"
    + CORE_COLUMNS
)

MAIN_ROWS_NEW: tuple[str, ...] = (
    "0,50.0,1.0,0,l0_qkv,idx_score,0,0,1,0,12,0,0,5000,5000,100.000,0.000,0.000,100.000,1200.0,12.0",
    "0,50.0,1.0,1,l0_qkv2,idx_score,0,0,1,0,12,2500,2500,7500,7500,100.000,0.000,50.000,150.000,1200.0,12.0",
    "0,50.0,1.0,2,l0_mme,mqa_qk,1,0,1,0,2,5000,5000,10000,10000,100.000,0.000,100.000,200.000,200.0,2.0",
    "0,50.0,1.0,3,l1_norm,layernorm,0,0,1,0,1,11000,11000,16000,16000,100.000,0.000,220.000,320.000,100.0,1.0",
    "0,50.0,1.0,4,l1_tail,rmsnorm,0,0,1,0,8,19000,19000,21500,21500,50.000,0.000,380.000,430.000,400.0,8.0",
    "0,50.0,1.0,5,l2_end,lmhead,1,0,1,0,1,22000,22000,24500,24500,50.000,0.000,440.000,490.000,50.0,1.0",
)


def retag_plan(rows: Sequence[str], plan_tag: str) -> list[str]:
    """Rewrite the `plan_tag` column (index 4) of every decode-CSV row."""
    out = []
    for row in rows:
        cols = row.split(",")
        cols[4] = plan_tag
        out.append(",".join(cols))
    return out


def drop_core_columns(rows: Sequence[str]) -> list[str]:
    """Drop the trailing `sum_core_us,avg_cores` columns -> legacy 19-column CSV."""
    return [",".join(row.split(",")[:-2]) for row in rows]


def csv_text(header: str, rows: Sequence[str]) -> str:
    return "\n".join([header, *rows]) + "\n"


# perf_atlas groups rows into one trace per plan_tag; collapsing every row onto a
# single plan_tag keeps exactly one trace regardless of the grouping policy, so
# the per-op union / alone / gap numbers stay identical to the harness timeline.
SINGLE_PLAN = "l0_step"
SINGLE_ROWS_NEW = retag_plan(MAIN_ROWS_NEW, SINGLE_PLAN)
SINGLE_ROWS_LEGACY = drop_core_columns(SINGLE_ROWS_NEW)

# --- 20-gap p95 fixture -----------------------------------------------------
# Row i spans 100 us; the gap that follows row i-1 is exactly i us (i = 1..20),
# so start_i = 100*i + i*(i+1)/2 us  ->  span = 2310 us, active = 2100 us.
GAP20_PLAN = "l0_norm"


def gap20_rows() -> list[str]:
    rows = []
    for i in range(21):
        start_us = 100 * i + (i * (i + 1)) // 2
        end_us = start_us + 100
        start_tick = start_us * 50
        end_tick = end_us * 50
        rows.append(
            ",".join(
                [
                    "0", "50.0", "1.0", str(i), GAP20_PLAN, "layernorm", "0", "0", "1", "0", "1",
                    str(start_tick), str(start_tick), str(end_tick), str(end_tick),
                    "100.000", "0.000", f"{start_us:.3f}", f"{end_us:.3f}", "100.0", "1.0",
                ]
            )
        )
    return rows


# --- 32-bit wrap-around fixture --------------------------------------------
# 0xFFFFFC18 = -1000 ticks, 0x00000FA0 = +4000 ticks: one row that starts before
# the 32-bit epoch wrap and ends 5000 ticks later (5000 / 50 MHz = 100 us).
WRAP_ROWS_NEW: tuple[str, ...] = (
    "0,50.0,1.0,0,l0_wrap,idx_score,0,0,1,0,12,4294966296,4294966296,4000,4000,"
    "100.000,0.000,0.000,100.000,1200.0,12.0",
    "0,50.0,1.0,1,l0_wrap,mqa_qk,1,0,1,0,2,5000,5000,10000,10000,"
    "100.000,0.000,120.000,220.000,200.0,2.0",
)

# --- prefill fixture --------------------------------------------------------
# [0,200] idx_wq (TPC, 16 cores), [100,300] mqa_qk (MME, 2 cores),
# [400,500] embed (TPC, 8 cores); one 100 us gap, 100 us of shadow overlap.
PREFILL_ROWS_NEW: tuple[str, ...] = (
    "0,0,0,4096,50.0,2.0,0,pf_step,idx_wq,0,0,1,0,16,0,0,10000,10000,"
    "200.000,0.000,0.000,200.000,3200.0,16.0",
    "0,0,0,4096,50.0,2.0,1,pf_step,mqa_qk,1,0,1,0,2,5000,5000,15000,15000,"
    "200.000,0.000,100.000,300.000,400.0,2.0",
    "0,0,0,4096,50.0,2.0,2,pf_step,embed,0,0,1,0,8,20000,20000,25000,25000,"
    "100.000,0.000,400.000,500.000,800.0,8.0",
)

# --- mixed-engine op family fixture ----------------------------------------
# mqa_commit_ln is fed by BOTH engines (mqa_qkv_commit is MME, layernorm is TPC):
#   [0,100] mqa_qk (MME)          [60,160] idx_score (TPC)
#   [200,300] mqa_qkv_commit (MME) [260,360] layernorm (TPC)  -> family union [200,360] = 160 us
#   [400,450] lmhead (MME)
MIXED_ROWS_NEW: tuple[str, ...] = (
    "0,50.0,1.0,0,l0_a,mqa_qk,1,0,1,0,2,0,0,5000,5000,100.000,0.000,0.000,100.000,200.0,2.0",
    "0,50.0,1.0,1,l0_b,idx_score,0,0,1,0,12,3000,3000,8000,8000,100.000,0.000,60.000,160.000,1200.0,12.0",
    "0,50.0,1.0,2,l1_c,mqa_qkv_commit,1,0,1,0,4,10000,10000,15000,15000,100.000,0.000,200.000,300.000,400.0,4.0",
    "0,50.0,1.0,3,l1_d,layernorm,0,0,1,0,12,13000,13000,18000,18000,100.000,0.000,260.000,360.000,1200.0,12.0",
    "0,50.0,1.0,4,l2_e,lmhead,1,0,1,0,1,20000,20000,22500,22500,50.000,0.000,400.000,450.000,50.0,1.0",
)

# --- legacy ts_tick / dur_tick schema (perf_atlas compatibility) ------------
TS_TICK_HEADER = "rank,mhz,host_ms,slot,plan_tag,op_name,is_mme,ts_tick,dur_tick"
TS_TICK_ROWS: tuple[str, ...] = (
    "0,50.0,1.0,0,t0,idx_score,0,0,5000",
    "0,50.0,1.0,1,t0,idx_score,0,2500,5000",
    "0,50.0,1.0,2,t0,mqa_qk,1,12000,2500",
)


class TickObservabilityTest(unittest.TestCase):
    """Exact hand-calculated expectations for NC-1 Items 3 & 4."""

    maxDiff = None

    # -- assertion helpers -------------------------------------------------

    def assertMetric(self, got: Any, expected: float, label: str) -> None:
        """Exact-to-3-decimals numeric comparison with a readable failure."""
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            self.fail(f"{label}: expected numeric {expected!r}, got {got!r}")
        self.assertAlmostEqual(
            float(got), float(expected), places=3, msg=f"{label}: expected {expected!r}, got {got!r}"
        )

    def field(self, mapping: Any, key: str, label: str) -> Any:
        """Fetch a required key, failing with the available keys when missing."""
        if not isinstance(mapping, dict):
            self.fail(f"{label}: expected a dict, got {type(mapping).__name__}: {mapping!r}")
        if key not in mapping:
            self.fail(f"{label}: missing key {key!r}; available keys: {sorted(mapping)}")
        return mapping[key]

    def gapValue(self, stats: Any, name: str, label: str) -> tuple[float, str]:
        """Read one gap statistic, tolerating `mean` / `mean_us` / `mean_ms`."""
        if not isinstance(stats, dict):
            self.fail(f"{label}: gap_stats must be a dict, got {type(stats).__name__}: {stats!r}")
        for suffix, unit in (("_us", "us"), ("_ms", "ms"), ("", "bare")):
            key = name + suffix
            if key in stats:
                value = stats[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    self.fail(f"{label}: gap_stats[{key!r}] must be numeric, got {value!r}")
                return float(value), unit
        self.fail(f"{label}: gap_stats missing {name!r}; available keys: {sorted(stats)}")

    def assertGapStats(
        self,
        stats: Any,
        label: str,
        *,
        count: int,
        mean_us: float,
        max_us: float,
        p95_us: float,
    ) -> None:
        """Assert an exact gap triple. Expected values are given in microseconds.

        The returned triple must equal the hand-computed us values exactly; for
        unit-suffixed keys the `${name}_us` / `${name}_ms` spelling is honored,
        and bare keys may use either convention as long as all three agree.
        """
        count_value, _ = self.gapValue(stats, "count", label)
        self.assertEqual(int(count_value), count, msg=f"{label}: gap count (got {count_value!r})")
        expected = (float(mean_us), float(max_us), float(p95_us))

        values: list[float] = []
        units: set[str] = set()
        for name in ("mean", "max", "p95"):
            value, unit = self.gapValue(stats, name, label)
            values.append(value)
            units.add(unit)
        self.assertEqual(
            len(units), 1, msg=f"{label}: mixed gap_stats unit suffixes: {stats!r}"
        )
        unit = next(iter(units))
        if unit == "us":
            candidates = ((1.0, "us"),)
        elif unit == "ms":
            candidates = ((1000.0, "ms"),)
        else:
            candidates = ((1.0, "bare-as-us"), (1000.0, "bare-as-ms"))
        for factor, tag in candidates:
            scaled = [v * factor for v in values]
            if all(abs(a - b) <= 1e-6 * max(1.0, abs(b)) for a, b in zip(scaled, expected)):
                return
        self.fail(
            f"{label}: gap_stats mean/max/p95 = {values} ({unit}) != expected us triple {expected}"
        )

    # -- fixture plumbing --------------------------------------------------

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmpdir = pathlib.Path(self._tmp.name)

    def writeCsv(self, name: str, text: str) -> pathlib.Path:
        path = self.tmpdir / name
        path.write_text(text, encoding="utf-8", newline="\n")
        return path

    def atlasParse(self, path: pathlib.Path, label: str) -> dict[str, Any]:
        try:
            data, notes = atlas._parse_tick_csv(path)
        except ValueError as exc:
            self.fail(f"{label}: perf_atlas._parse_tick_csv raised ValueError: {exc}")
        self.assertIsInstance(data, dict, msg=f"{label}: _parse_tick_csv must return a dict payload")
        self.assertIsInstance(notes, list, msg=f"{label}: notes must be a list")
        return data

    def atlasSingleTrace(self, data: dict[str, Any], label: str) -> dict[str, Any]:
        """Return the only trace of a single-plan CSV (key-name agnostic)."""
        cases = self.field(data, "cases", label)
        self.assertEqual(len(cases), 1, msg=f"{label}: expected exactly 1 case, got {sorted(cases)}")
        case = next(iter(cases.values()))
        traces = self.field(case, "traces", label)
        self.assertEqual(
            len(traces), 1, msg=f"{label}: expected exactly 1 trace, got {sorted(traces)}"
        )
        trace = next(iter(traces.values()))
        self.assertIsInstance(trace, dict, msg=f"{label}: trace must be a dict")
        return trace

    # ------------------------------------------------------------------
    # 1. New-schema decode CSV (harness)
    # ------------------------------------------------------------------

    def test_new_schema_decode_csv_harness_exact_metrics(self) -> None:
        res = harness.parse_tick_csv_text(csv_text(DECODE_HEADER_NEW, MAIN_ROWS_NEW))
        label = "harness/new-schema"

        self.assertEqual(self.field(res, "events", label), 6)
        self.assertMetric(self.field(res, "host_ms", label), 1.0, f"{label} host_ms")
        self.assertMetric(self.field(res, "span_ms", label), 0.490, f"{label} span_ms")
        self.assertMetric(self.field(res, "host_outside_ms", label), 0.510, f"{label} host_outside_ms")
        self.assertMetric(self.field(res, "active_ms", label), 0.400, f"{label} active_ms")
        self.assertMetric(self.field(res, "mme_ms", label), 0.150, f"{label} mme_ms")
        self.assertMetric(self.field(res, "tpc_ms", label), 0.300, f"{label} tpc_ms")
        self.assertMetric(self.field(res, "overlap_ms", label), 0.050, f"{label} overlap_ms")
        self.assertMetric(self.field(res, "comm_gap_ms", label), 0.0, f"{label} comm_gap_ms")
        self.assertEqual(self.field(res, "comm_n", label), 0)
        self.assertMetric(self.field(res, "other_gap_ms", label), 0.090, f"{label} other_gap_ms")

        # --- true union vs naive sum (repeated op_name across two plan_tags) ---
        union = self.field(res, "ops_union_ms", label)
        summed = self.field(res, "ops_sum_ms", label)
        self.assertMetric(self.field(union, "idx_score", label), 0.150, f"{label} ops_union_ms[idx_score]")
        self.assertMetric(self.field(summed, "idx_score", label), 0.200, f"{label} ops_sum_ms[idx_score]")
        self.assertMetric(self.field(union, "mqa_qk", label), 0.100, f"{label} ops_union_ms[mqa_qk]")
        self.assertMetric(self.field(union, "mqa_commit_ln", label), 0.100, f"{label} ops_union_ms[mqa_commit_ln]")
        self.assertMetric(self.field(union, "lmhead_arg", label), 0.050, f"{label} ops_union_ms[lmhead_arg]")

        counts = self.field(res, "ops_cnt", label)
        self.assertEqual(self.field(counts, "idx_score", label), 2)
        self.assertEqual(self.field(counts, "mqa_qk", label), 1)
        self.assertEqual(self.field(counts, "mqa_commit_ln", label), 1)
        self.assertEqual(self.field(counts, "lmhead_arg", label), 1)

        # --- alone time (family time not shadowed by any other event) ---
        alone = self.field(res, "ops_alone_ms", label)
        self.assertMetric(self.field(alone, "idx_score", label), 0.100, f"{label} ops_alone_ms[idx_score]")
        self.assertMetric(self.field(alone, "mqa_qk", label), 0.050, f"{label} ops_alone_ms[mqa_qk]")
        self.assertMetric(self.field(alone, "mqa_commit_ln", label), 0.100, f"{label} ops_alone_ms[mqa_commit_ln]")
        self.assertMetric(self.field(alone, "lmhead_arg", label), 0.050, f"{label} ops_alone_ms[lmhead_arg]")
        active_families = {"idx_score", "mqa_qk", "mqa_commit_ln", "lmhead_arg"}
        for fam in harness.OP_FAMILIES:
            if fam in active_families:
                continue
            self.assertMetric(
                alone.get(fam, 0.0), 0.0, f"{label} ops_alone_ms[{fam}] (no rows -> 0)"
            )

        # --- core accounting from sum_core_us / avg_cores ---
        self.assertIs(self.field(res, "has_core_metrics", label), True, msg=f"{label} has_core_metrics")
        self.assertMetric(self.field(res, "tpc_avg_cores", label), 9.667, f"{label} tpc_avg_cores")
        self.assertMetric(self.field(res, "mme_avg_cores", label), 1.667, f"{label} mme_avg_cores")
        avg = self.field(res, "ops_avg_cores", label)
        self.assertMetric(self.field(avg, "idx_score", label), 16.0, f"{label} ops_avg_cores[idx_score]")
        self.assertMetric(self.field(avg, "mqa_qk", label), 2.0, f"{label} ops_avg_cores[mqa_qk]")
        self.assertMetric(self.field(avg, "mqa_commit_ln", label), 1.0, f"{label} ops_avg_cores[mqa_commit_ln]")
        self.assertMetric(self.field(avg, "lmhead_arg", label), 1.0, f"{label} ops_avg_cores[lmhead_arg]")

        # --- gap distribution: [10, 20, 60] us ---
        self.assertGapStats(
            self.field(res, "gap_stats", label),
            label,
            count=3,
            mean_us=30.0,
            max_us=60.0,
            p95_us=60.0,
        )

    # ------------------------------------------------------------------
    # 2. Legacy CSV without sum_core_us,avg_cores (harness + perf_atlas)
    # ------------------------------------------------------------------

    def test_legacy_csv_harness_degrades_core_metrics_only(self) -> None:
        new = harness.parse_tick_csv_text(csv_text(DECODE_HEADER_NEW, MAIN_ROWS_NEW))
        legacy_rows = drop_core_columns(MAIN_ROWS_NEW)
        legacy = harness.parse_tick_csv_text(csv_text(DECODE_HEADER_LEGACY, legacy_rows))
        label = "harness/legacy"

        # Core metrics degrade to None instead of inventing numbers.
        self.assertIs(self.field(legacy, "has_core_metrics", label), False, msg=f"{label} has_core_metrics")
        self.assertIsNone(self.field(legacy, "tpc_avg_cores", label), msg=f"{label} tpc_avg_cores")
        self.assertIsNone(self.field(legacy, "mme_avg_cores", label), msg=f"{label} mme_avg_cores")
        avg = self.field(legacy, "ops_avg_cores", label)
        self.assertIn("idx_score", avg, msg=f"{label}: ops_avg_cores must stay family-keyed")
        for fam, value in avg.items():
            self.assertIsNone(value, msg=f"{label}: ops_avg_cores[{fam}] must be None without core columns")

        # Everything geometric is bit-identical to the new-schema parse.
        for key in (
            "events",
            "host_ms",
            "span_ms",
            "host_outside_ms",
            "active_ms",
            "mme_ms",
            "tpc_ms",
            "overlap_ms",
            "comm_gap_ms",
            "comm_n",
            "other_gap_ms",
        ):
            self.assertEqual(
                self.field(legacy, key, label),
                self.field(new, key, "harness/new-schema"),
                msg=f"{label}: {key} must be identical with and without core columns",
            )
        for key in ("ops_union_ms", "ops_sum_ms", "ops_cnt"):
            self.assertEqual(
                self.field(legacy, key, label),
                self.field(new, key, "harness/new-schema"),
                msg=f"{label}: {key} must be identical with and without core columns",
            )

        new_alone = self.field(new, "ops_alone_ms", "harness/new-schema")
        legacy_alone = self.field(legacy, "ops_alone_ms", label)
        self.assertEqual(
            sorted(legacy_alone), sorted(new_alone), msg=f"{label}: ops_alone_ms key set"
        )
        for fam, value in new_alone.items():
            self.assertMetric(
                legacy_alone[fam], float(value), f"{label} ops_alone_ms[{fam}] vs new-schema"
            )

        # Explicit anchors: idx_score union is 0.150 (naive sum 0.200), gaps [10,20,60].
        self.assertMetric(
            self.field(self.field(legacy, "ops_union_ms", label), "idx_score", label),
            0.150,
            f"{label} ops_union_ms[idx_score]",
        )
        self.assertMetric(
            self.field(self.field(legacy, "ops_alone_ms", label), "idx_score", label),
            0.100,
            f"{label} ops_alone_ms[idx_score]",
        )
        self.assertGapStats(
            self.field(legacy, "gap_stats", label),
            label,
            count=3,
            mean_us=30.0,
            max_us=60.0,
            p95_us=60.0,
        )

    def test_legacy_csv_atlas_parses_and_unions_ops(self) -> None:
        # The exact 6-row legacy CSV from item 2 (six distinct plan_tags) must parse.
        legacy_path = self.writeCsv(
            "nc1_legacy_multi_plan.csv", csv_text(DECODE_HEADER_LEGACY, drop_core_columns(MAIN_ROWS_NEW))
        )
        data = self.atlasParse(legacy_path, "atlas/legacy-multi")
        cases = self.field(data, "cases", "atlas/legacy-multi")
        self.assertEqual(len(cases), 1, msg="atlas/legacy-multi: one CSV -> one case")
        traces = self.field(next(iter(cases.values())), "traces", "atlas/legacy-multi")
        self.assertGreaterEqual(len(traces), 1, msg="atlas/legacy-multi: no traces parsed")
        for key, trace in traces.items():
            label = f"atlas/legacy-multi[{key}]"
            self.assertIs(
                self.field(trace, "has_core_metrics", label), False, msg=f"{label} has_core_metrics"
            )
            self.assertIsNone(self.field(trace, "tpc_avg_cores", label), msg=f"{label} tpc_avg_cores")
            self.assertIsNone(self.field(trace, "mme_avg_cores", label), msg=f"{label} mme_avg_cores")
            self.field(trace, "ops_alone_ms", label)
            self.field(trace, "gap_stats", label)

        # Single-plan copy of the same timeline: exactly one trace, so the per-op
        # union / alone / gap numbers are fully determined regardless of grouping.
        single_path = self.writeCsv(
            "nc1_legacy_single_plan.csv", csv_text(DECODE_HEADER_LEGACY, SINGLE_ROWS_LEGACY)
        )
        trace = self.atlasSingleTrace(
            self.atlasParse(single_path, "atlas/legacy-single"), "atlas/legacy-single"
        )
        label = "atlas/legacy-single"

        self.assertIs(self.field(trace, "has_core_metrics", label), False, msg=f"{label} has_core_metrics")
        self.assertIsNone(self.field(trace, "tpc_avg_cores", label), msg=f"{label} tpc_avg_cores")
        self.assertIsNone(self.field(trace, "mme_avg_cores", label), msg=f"{label} mme_avg_cores")

        self.assertMetric(self.field(trace, "span_ms", label), 0.490, f"{label} span_ms")
        self.assertMetric(self.field(trace, "active_ms", label), 0.400, f"{label} active_ms")
        self.assertMetric(self.field(trace, "mme_ms", label), 0.150, f"{label} mme_ms")
        self.assertMetric(self.field(trace, "tpc_ms", label), 0.300, f"{label} tpc_ms")
        self.assertMetric(self.field(trace, "overlap_ms", label), 0.050, f"{label} overlap_ms")
        self.assertMetric(self.field(trace, "other_gap_ms", label), 0.090, f"{label} other_gap_ms")

        ops = self.field(trace, "ops_union_ms", label)
        # Two idx_score rows overlap on [50,150]: union 0.150, NEVER the naive sum 0.200.
        self.assertMetric(self.field(ops, "idx_score", label), 0.150, f"{label} ops_union_ms[idx_score]")
        self.assertMetric(self.field(ops, "mqa_qk", label), 0.100, f"{label} ops_union_ms[mqa_qk]")

        alone = self.field(trace, "ops_alone_ms", label)
        self.assertMetric(self.field(alone, "idx_score", label), 0.100, f"{label} ops_alone_ms[idx_score]")
        self.assertMetric(self.field(alone, "mqa_qk", label), 0.050, f"{label} ops_alone_ms[mqa_qk]")

        self.assertGapStats(
            self.field(trace, "gap_stats", label),
            label,
            count=3,
            mean_us=30.0,
            max_us=60.0,
            p95_us=60.0,
        )

        # diagnose() must survive the same raw CSV and surface the unioned op time.
        try:
            payload = atlas.diagnose(str(single_path))
        except ValueError as exc:
            self.fail(f"atlas/diagnose: raised ValueError on a legacy tick CSV: {exc}")
        self.assertEqual(payload["trace_format"], "device_tick_csv")
        self.assertEqual(len(payload["traces"]), 1, msg="atlas/diagnose: expected exactly 1 trace")
        raw = payload["traces"][0]["raw"]
        self.assertMetric(raw.get("span_ms"), 0.490, "atlas/diagnose raw[span_ms]")
        self.assertMetric(raw.get("active_ms"), 0.400, "atlas/diagnose raw[active_ms]")
        self.assertMetric(raw.get("mme_ms"), 0.150, "atlas/diagnose raw[mme_ms]")
        self.assertMetric(raw.get("tpc_ms"), 0.300, "atlas/diagnose raw[tpc_ms]")
        self.assertMetric(
            self.field(raw.get("ops_union_ms"), "idx_score", "atlas/diagnose"),
            0.150,
            "atlas/diagnose raw[ops_union_ms][idx_score]",
        )

    def test_new_schema_atlas_core_metrics_and_union(self) -> None:
        path = self.writeCsv(
            "nc1_new_single_plan.csv", csv_text(DECODE_HEADER_NEW, SINGLE_ROWS_NEW)
        )
        trace = self.atlasSingleTrace(self.atlasParse(path, "atlas/new-schema"), "atlas/new-schema")
        label = "atlas/new-schema"

        self.assertMetric(self.field(trace, "span_ms", label), 0.490, f"{label} span_ms")
        self.assertMetric(self.field(trace, "active_ms", label), 0.400, f"{label} active_ms")
        self.assertMetric(self.field(trace, "mme_ms", label), 0.150, f"{label} mme_ms")
        self.assertMetric(self.field(trace, "tpc_ms", label), 0.300, f"{label} tpc_ms")
        self.assertMetric(self.field(trace, "overlap_ms", label), 0.050, f"{label} overlap_ms")

        ops = self.field(trace, "ops_union_ms", label)
        self.assertMetric(self.field(ops, "idx_score", label), 0.150, f"{label} ops_union_ms[idx_score]")
        self.assertMetric(self.field(ops, "mqa_qk", label), 0.100, f"{label} ops_union_ms[mqa_qk]")

        self.assertIs(self.field(trace, "has_core_metrics", label), True, msg=f"{label} has_core_metrics")
        self.assertMetric(self.field(trace, "tpc_avg_cores", label), 9.667, f"{label} tpc_avg_cores")
        self.assertMetric(self.field(trace, "mme_avg_cores", label), 1.667, f"{label} mme_avg_cores")
        self.assertGapStats(
            self.field(trace, "gap_stats", label),
            label,
            count=3,
            mean_us=30.0,
            max_us=60.0,
            p95_us=60.0,
        )

    # ------------------------------------------------------------------
    # 3. 20-gap p95 exactness (nearest-rank)
    # ------------------------------------------------------------------

    def test_gap_p95_twenty_gaps_is_nearest_rank_not_max(self) -> None:
        text = csv_text(DECODE_HEADER_NEW, gap20_rows())
        res = harness.parse_tick_csv_text(text)
        label = "harness/gap20"

        self.assertEqual(self.field(res, "events", label), 21)
        self.assertMetric(self.field(res, "span_ms", label), 2.310, f"{label} span_ms")
        self.assertMetric(self.field(res, "active_ms", label), 2.100, f"{label} active_ms")
        self.assertMetric(self.field(res, "other_gap_ms", label), 0.210, f"{label} other_gap_ms")

        stats = self.field(res, "gap_stats", label)
        self.assertGapStats(stats, label, count=20, mean_us=10.5, max_us=20.0, p95_us=19.0)
        # p95 = sorted[ceil(0.95 * 20) - 1] = sorted[18] = 19 us, distinct from max = 20 us.
        p95, _ = self.gapValue(stats, "p95", label)
        top, _ = self.gapValue(stats, "max", label)
        self.assertNotAlmostEqual(
            p95 * (1000.0 if abs(p95) < 1.0 else 1.0),
            top * (1000.0 if abs(top) < 1.0 else 1.0),
            places=3,
            msg=f"{label}: p95 must not collapse onto max (stats={stats!r})",
        )

        # Same 21-gap timeline through perf_atlas (single plan_tag -> one trace).
        path = self.writeCsv("nc1_gap20_single_plan.csv", text)
        trace = self.atlasSingleTrace(self.atlasParse(path, "atlas/gap20"), "atlas/gap20")
        self.assertGapStats(
            self.field(trace, "gap_stats", "atlas/gap20"),
            "atlas/gap20",
            count=20,
            mean_us=10.5,
            max_us=20.0,
            p95_us=19.0,
        )

    # ------------------------------------------------------------------
    # 4. 32-bit wrap-around
    # ------------------------------------------------------------------

    def test_wrap_around_32bit_ticks(self) -> None:
        res = harness.parse_tick_csv_text(csv_text(DECODE_HEADER_NEW, WRAP_ROWS_NEW))
        label = "harness/wrap32"

        self.assertEqual(self.field(res, "events", label), 2)
        # Row 1: t_start_min = 0xFFFFFC18 (-1000 ticks), t_end_max = 0x00000FA0
        # (+4000 ticks) -> 5000 ticks / 50 MHz = 100 us = 0.100 ms.
        self.assertMetric(self.field(res, "span_ms", label), 0.220, f"{label} span_ms")
        self.assertMetric(self.field(res, "active_ms", label), 0.200, f"{label} active_ms")
        self.assertMetric(self.field(res, "mme_ms", label), 0.100, f"{label} mme_ms")
        self.assertMetric(self.field(res, "tpc_ms", label), 0.100, f"{label} tpc_ms")
        self.assertMetric(self.field(res, "overlap_ms", label), 0.0, f"{label} overlap_ms")
        self.assertMetric(self.field(res, "other_gap_ms", label), 0.020, f"{label} other_gap_ms")
        self.assertMetric(
            self.field(self.field(res, "ops_union_ms", label), "idx_score", label),
            0.100,
            f"{label} ops_union_ms[idx_score]",
        )
        self.assertMetric(
            self.field(self.field(res, "ops_alone_ms", label), "idx_score", label),
            0.100,
            f"{label} ops_alone_ms[idx_score]",
        )
        self.assertIs(self.field(res, "has_core_metrics", label), True, msg=f"{label} has_core_metrics")
        self.assertMetric(self.field(res, "tpc_avg_cores", label), 12.0, f"{label} tpc_avg_cores")
        self.assertMetric(self.field(res, "mme_avg_cores", label), 2.0, f"{label} mme_avg_cores")
        self.assertGapStats(
            self.field(res, "gap_stats", label),
            label,
            count=1,
            mean_us=20.0,
            max_us=20.0,
            p95_us=20.0,
        )

    # ------------------------------------------------------------------
    # 5. Prefill CSV schema (extra L,pos0,chunk_T columns)
    # ------------------------------------------------------------------

    def test_prefill_csv_schema_both_parsers(self) -> None:
        text = csv_text(PREFILL_HEADER_NEW, PREFILL_ROWS_NEW)
        res = harness.parse_tick_csv_text(text)
        label = "harness/prefill"

        self.assertEqual(self.field(res, "events", label), 3)
        self.assertMetric(self.field(res, "host_ms", label), 2.0, f"{label} host_ms")
        self.assertMetric(self.field(res, "span_ms", label), 0.500, f"{label} span_ms")
        self.assertMetric(self.field(res, "active_ms", label), 0.400, f"{label} active_ms")
        self.assertMetric(self.field(res, "mme_ms", label), 0.200, f"{label} mme_ms")
        self.assertMetric(self.field(res, "tpc_ms", label), 0.300, f"{label} tpc_ms")
        self.assertMetric(self.field(res, "overlap_ms", label), 0.100, f"{label} overlap_ms")
        self.assertMetric(self.field(res, "other_gap_ms", label), 0.100, f"{label} other_gap_ms")

        ops = self.field(res, "ops_union_ms", label)
        self.assertMetric(self.field(ops, "idx_wq", label), 0.200, f"{label} ops_union_ms[idx_wq]")
        self.assertMetric(self.field(ops, "mqa_qk", label), 0.200, f"{label} ops_union_ms[mqa_qk]")
        self.assertMetric(self.field(ops, "embed", label), 0.100, f"{label} ops_union_ms[embed]")

        alone = self.field(res, "ops_alone_ms", label)
        self.assertMetric(self.field(alone, "idx_wq", label), 0.100, f"{label} ops_alone_ms[idx_wq]")
        self.assertMetric(self.field(alone, "mqa_qk", label), 0.100, f"{label} ops_alone_ms[mqa_qk]")
        self.assertMetric(self.field(alone, "embed", label), 0.100, f"{label} ops_alone_ms[embed]")

        self.assertIs(self.field(res, "has_core_metrics", label), True, msg=f"{label} has_core_metrics")
        self.assertMetric(self.field(res, "tpc_avg_cores", label), 13.333, f"{label} tpc_avg_cores")
        self.assertMetric(self.field(res, "mme_avg_cores", label), 2.0, f"{label} mme_avg_cores")
        avg = self.field(res, "ops_avg_cores", label)
        self.assertMetric(self.field(avg, "idx_wq", label), 16.0, f"{label} ops_avg_cores[idx_wq]")
        self.assertMetric(self.field(avg, "mqa_qk", label), 2.0, f"{label} ops_avg_cores[mqa_qk]")
        self.assertMetric(self.field(avg, "embed", label), 8.0, f"{label} ops_avg_cores[embed]")
        self.assertGapStats(
            self.field(res, "gap_stats", label),
            label,
            count=1,
            mean_us=100.0,
            max_us=100.0,
            p95_us=100.0,
        )

        path = self.writeCsv("nc1_prefill.csv", text)
        trace = self.atlasSingleTrace(self.atlasParse(path, "atlas/prefill"), "atlas/prefill")
        label = "atlas/prefill"
        self.assertMetric(self.field(trace, "span_ms", label), 0.500, f"{label} span_ms")
        self.assertMetric(self.field(trace, "active_ms", label), 0.400, f"{label} active_ms")
        self.assertMetric(self.field(trace, "mme_ms", label), 0.200, f"{label} mme_ms")
        self.assertMetric(self.field(trace, "tpc_ms", label), 0.300, f"{label} tpc_ms")
        self.assertMetric(self.field(trace, "overlap_ms", label), 0.100, f"{label} overlap_ms")
        self.assertMetric(self.field(trace, "other_gap_ms", label), 0.100, f"{label} other_gap_ms")
        trace_ops = self.field(trace, "ops_union_ms", label)
        self.assertMetric(self.field(trace_ops, "idx_wq", label), 0.200, f"{label} ops_union_ms[idx_wq]")
        self.assertMetric(self.field(trace_ops, "mqa_qk", label), 0.200, f"{label} ops_union_ms[mqa_qk]")
        self.assertMetric(self.field(trace_ops, "embed", label), 0.100, f"{label} ops_union_ms[embed]")
        self.assertIs(self.field(trace, "has_core_metrics", label), True, msg=f"{label} has_core_metrics")
        self.assertMetric(self.field(trace, "tpc_avg_cores", label), 13.333, f"{label} tpc_avg_cores")
        self.assertMetric(self.field(trace, "mme_avg_cores", label), 2.0, f"{label} mme_avg_cores")

    # ------------------------------------------------------------------
    # 6. Legacy ts_tick/dur_tick CSV compatibility (perf_atlas)
    # ------------------------------------------------------------------

    def test_legacy_ts_tick_dur_tick_atlas_compat(self) -> None:
        # idx_score [0,100] + [50,150] -> union 150 us (naive sum 200 us)
        # mqa_qk [240,290] -> 50 us, one 90 us gap in between.
        path = self.writeCsv("nc1_ts_tick.csv", csv_text(TS_TICK_HEADER, TS_TICK_ROWS))
        trace = self.atlasSingleTrace(self.atlasParse(path, "atlas/ts_tick"), "atlas/ts_tick")
        label = "atlas/ts_tick"

        self.assertMetric(self.field(trace, "span_ms", label), 0.290, f"{label} span_ms")
        self.assertMetric(self.field(trace, "active_ms", label), 0.200, f"{label} active_ms")
        self.assertMetric(self.field(trace, "mme_ms", label), 0.050, f"{label} mme_ms")
        self.assertMetric(self.field(trace, "tpc_ms", label), 0.150, f"{label} tpc_ms")
        self.assertMetric(self.field(trace, "overlap_ms", label), 0.0, f"{label} overlap_ms")
        self.assertMetric(self.field(trace, "other_gap_ms", label), 0.090, f"{label} other_gap_ms")

        ops = self.field(trace, "ops_union_ms", label)
        self.assertMetric(self.field(ops, "idx_score", label), 0.150, f"{label} ops_union_ms[idx_score]")
        self.assertMetric(self.field(ops, "mqa_qk", label), 0.050, f"{label} ops_union_ms[mqa_qk]")

        alone = self.field(trace, "ops_alone_ms", label)
        # Neither family overlaps the other: both run fully alone.
        self.assertMetric(self.field(alone, "idx_score", label), 0.150, f"{label} ops_alone_ms[idx_score]")
        self.assertMetric(self.field(alone, "mqa_qk", label), 0.050, f"{label} ops_alone_ms[mqa_qk]")

        self.assertIs(self.field(trace, "has_core_metrics", label), False, msg=f"{label} has_core_metrics")
        self.assertIsNone(self.field(trace, "tpc_avg_cores", label), msg=f"{label} tpc_avg_cores")
        self.assertIsNone(self.field(trace, "mme_avg_cores", label), msg=f"{label} mme_avg_cores")
        self.assertGapStats(
            self.field(trace, "gap_stats", label),
            label,
            count=1,
            mean_us=90.0,
            max_us=90.0,
            p95_us=90.0,
        )

    # ------------------------------------------------------------------
    # 7. Empty / invalid header must still raise ValueError
    # ------------------------------------------------------------------

    def test_atlas_rejects_empty_and_invalid_header(self) -> None:
        empty_path = self.writeCsv("nc1_empty.csv", "")
        with self.assertRaises(ValueError, msg="empty CSV must raise ValueError"):
            atlas._parse_tick_csv(empty_path)

        blank_path = self.writeCsv("nc1_blank.csv", "\n   \n\n")
        with self.assertRaises(ValueError, msg="whitespace-only CSV must raise ValueError"):
            atlas._parse_tick_csv(blank_path)

        bad_path = self.writeCsv("nc1_bad_header.csv", "alpha,beta,gamma\n1,2,3\n")
        with self.assertRaises(ValueError, msg="header without any tick column must raise ValueError"):
            atlas._parse_tick_csv(bad_path)

    # ------------------------------------------------------------------
    # 8. Mixed-engine op family alone_ms (harness)
    # ------------------------------------------------------------------

    def test_mixed_engine_family_alone_ms(self) -> None:
        # Fixture sanity: these op names/plan tags map to the intended families.
        self.assertEqual(
            set(harness._family_flags("mqa_qk", "l0_a")), {"mqa_qk"}
        )
        self.assertEqual(
            set(harness._family_flags("idx_score", "l0_b")), {"idx_score"}
        )
        self.assertEqual(
            set(harness._family_flags("mqa_qkv_commit", "l1_c")), {"mqa_commit_ln"}
        )
        self.assertEqual(
            set(harness._family_flags("layernorm", "l1_d")), {"mqa_commit_ln"}
        )
        self.assertEqual(
            set(harness._family_flags("lmhead", "l2_e")), {"lmhead_arg"}
        )

        res = harness.parse_tick_csv_text(csv_text(DECODE_HEADER_NEW, MIXED_ROWS_NEW))
        label = "harness/mixed"

        self.assertEqual(self.field(res, "events", label), 5)
        self.assertMetric(self.field(res, "span_ms", label), 0.450, f"{label} span_ms")
        self.assertMetric(self.field(res, "active_ms", label), 0.370, f"{label} active_ms")
        self.assertMetric(self.field(res, "mme_ms", label), 0.250, f"{label} mme_ms")
        self.assertMetric(self.field(res, "tpc_ms", label), 0.200, f"{label} tpc_ms")
        self.assertMetric(self.field(res, "overlap_ms", label), 0.080, f"{label} overlap_ms")
        self.assertMetric(self.field(res, "other_gap_ms", label), 0.080, f"{label} other_gap_ms")

        # mqa_commit_ln is fed by one MME row ([200,300]) and one TPC row ([260,360]).
        counts = self.field(res, "ops_cnt", label)
        self.assertEqual(self.field(counts, "mqa_commit_ln", label), 2)

        ops = self.field(res, "ops_union_ms", label)
        self.assertMetric(self.field(ops, "mqa_qk", label), 0.100, f"{label} ops_union_ms[mqa_qk]")
        self.assertMetric(self.field(ops, "idx_score", label), 0.100, f"{label} ops_union_ms[idx_score]")
        self.assertMetric(self.field(ops, "mqa_commit_ln", label), 0.160, f"{label} ops_union_ms[mqa_commit_ln]")
        self.assertMetric(self.field(ops, "lmhead_arg", label), 0.050, f"{label} ops_union_ms[lmhead_arg]")

        alone = self.field(res, "ops_alone_ms", label)
        # mqa_qk [0,100] is shadowed by idx_score on [60,100] -> 60 us alone.
        self.assertMetric(self.field(alone, "mqa_qk", label), 0.060, f"{label} ops_alone_ms[mqa_qk]")
        # idx_score [60,160] is shadowed by mqa_qk on [60,100] -> 60 us alone.
        self.assertMetric(self.field(alone, "idx_score", label), 0.060, f"{label} ops_alone_ms[idx_score]")
        # The mixed-engine family [200,360] never overlaps any other event -> fully alone.
        self.assertMetric(
            self.field(alone, "mqa_commit_ln", label), 0.160, f"{label} ops_alone_ms[mqa_commit_ln]"
        )
        self.assertMetric(self.field(alone, "lmhead_arg", label), 0.050, f"{label} ops_alone_ms[lmhead_arg]")

        self.assertIs(self.field(res, "has_core_metrics", label), True, msg=f"{label} has_core_metrics")
        # TPC: (1200 + 1200) / (100 + 100) = 2400 / 200 = 12.0
        self.assertMetric(self.field(res, "tpc_avg_cores", label), 12.0, f"{label} tpc_avg_cores")
        # MME: (200 + 400 + 50) / (100 + 100 + 50) = 650 / 250 = 2.6
        self.assertMetric(self.field(res, "mme_avg_cores", label), 2.6, f"{label} mme_avg_cores")
        avg = self.field(res, "ops_avg_cores", label)
        # Mixed family: (400 + 1200) / 160 = 10.0
        self.assertMetric(self.field(avg, "mqa_commit_ln", label), 10.0, f"{label} ops_avg_cores[mqa_commit_ln]")
        self.assertMetric(self.field(avg, "mqa_qk", label), 2.0, f"{label} ops_avg_cores[mqa_qk]")
        self.assertMetric(self.field(avg, "idx_score", label), 12.0, f"{label} ops_avg_cores[idx_score]")
        self.assertMetric(self.field(avg, "lmhead_arg", label), 1.0, f"{label} ops_avg_cores[lmhead_arg]")

        self.assertGapStats(
            self.field(res, "gap_stats", label),
            label,
            count=2,
            mean_us=40.0,
            max_us=40.0,
            p95_us=40.0,
        )

    # ------------------------------------------------------------------
    # 9. Empty CSV through the harness keeps the trace-metrics contract
    # ------------------------------------------------------------------

    def test_empty_csv_harness_keeps_empty_metrics_contract(self) -> None:
        res = harness.parse_tick_csv_text(csv_text(DECODE_HEADER_NEW, ()))
        label = "harness/empty"

        self.assertEqual(self.field(res, "events", label), 0)
        self.assertMetric(self.field(res, "span_ms", label), 0.0, f"{label} span_ms")
        self.assertMetric(self.field(res, "active_ms", label), 0.0, f"{label} active_ms")
        self.assertIs(self.field(res, "has_core_metrics", label), False, msg=f"{label} has_core_metrics")
        self.assertIsNone(self.field(res, "tpc_avg_cores", label), msg=f"{label} tpc_avg_cores")
        self.assertIsNone(self.field(res, "mme_avg_cores", label), msg=f"{label} mme_avg_cores")
        self.assertGapStats(
            self.field(res, "gap_stats", label),
            label,
            count=0,
            mean_us=0.0,
            max_us=0.0,
            p95_us=0.0,
        )

    def test_partitioned_tpc_alone_ms_matches_yage(self) -> None:
        # Two pure-TPC families overlap on [0, 100] us while MME only runs on [150, 200] us.
        # Under yage activity.py semantics, pure-TPC alone_ms measures time not shadowed by MME (= 0.100 ms),
        # NOT time not shadowed by another TPC op (= 0.000 ms).
        rows = (
            "0,50.0,1.0,0,l0_p0,idx_score,0,0,1,0,12,0,0,5000,5000,100.000,0.000,0.000,100.000,1200.0,12.0",
            "0,50.0,1.0,1,l0_p1,layernorm,0,0,1,0,12,0,0,5000,5000,100.000,0.000,0.000,100.000,1200.0,12.0",
            "0,50.0,1.0,2,l0_m0,mqa_qk,1,0,1,0,2,7500,7500,10000,10000,50.000,0.000,150.000,200.000,100.0,2.0",
        )
        res = harness.parse_tick_csv_text(csv_text(DECODE_HEADER_NEW, rows))
        self.assertMetric(res["ops_alone_ms"]["idx_score"], 0.100, "harness/part idx_score alone_ms")
        self.assertMetric(res["ops_alone_ms"]["mqa_commit_ln"], 0.100, "harness/part mqa_commit_ln alone_ms")
        self.assertMetric(res["ops_alone_ms"]["mqa_qk"], 0.050, "harness/part mqa_qk alone_ms")
        # Partitioned 12+12 TPC cores over union [0,100] us -> exactly 24.0 avg TPCs (never >24.0).
        self.assertMetric(res["tpc_avg_cores"], 24.0, "harness/part tpc_avg_cores")
        self.assertMetric(res["mme_avg_cores"], 2.0, "harness/part mme_avg_cores")


if __name__ == "__main__":
    unittest.main(verbosity=2)
