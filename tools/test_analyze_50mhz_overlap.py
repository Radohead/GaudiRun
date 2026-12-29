#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone unit & prove-RED/GREEN tests for tools/analyze_50mhz_overlap.py.

Covers:
  - Win5A shared-slot overwrite false-bubble isolation (O1 / O1b / O2 / O3)
  - Genuine one-off layer plan non-false-positive guard (e.g. single-layer Engram)
  - Tiny launch-gap non-scoop guard (< 15 us stays in cross_plan_bubble_us)
  - Rule 15 exact wall-clock conservation (<= 0.000002 ms)
  - Heterogeneous DP0/DP1 active-cohort summary reporting
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analyze_50mhz_overlap as mod  # noqa: E402


class TestAnalyze50MhzOverwriteIsolation(unittest.TestCase):
    def test_builtin_self_test_suite(self) -> None:
        self.assertEqual(mod.run_self_test(), 0)

    def test_prove_red_and_green_win5a_40l_overwrite(self) -> None:
        """Shared tp8_moe (L39-only) + aliased indexer (L36-only) MUST NOT pollute cross_plan."""
        rows = []
        t = 0.0
        idx_l = {2, 8, 14, 20, 24, 28, 32, 36}
        for l in range(40):
            if l in idx_l:
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": f"c1_pre_idx_a_L{l}", "op_name": "d_wqa_f8_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t, "rel_end_us": t + 40.0, "dur_us": 40.0})
                t += 40.0
                if l == 36:
                    rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": "idx_mme_4k_L20", "op_name": "mme_idx_dot", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t + 6.0, "rel_end_us": t + 66.0, "dur_us": 60.0})
                    rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": "idx_tail_s1", "op_name": "dsv41_indexer_score_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t + 66.0, "rel_end_us": t + 116.0, "dur_us": 50.0})
                t += 116.0
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": f"c1_pre_idx_b_L{l}", "op_name": "d_att_qk", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t, "rel_end_us": t + 40.0, "dur_us": 40.0})
                t += 40.0
            else:
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": f"c1_pre_L{l}", "op_name": "d_wqa_f8_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t, "rel_end_us": t + 80.0, "dur_us": 80.0})
                t += 80.0
            t += 23.0  # Real TP4 Attn AR
            rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": f"c1_post_attn_L{l}", "op_name": "d_wob_tp4_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t, "rel_end_us": t + 45.0, "dur_us": 45.0})
            t += 45.0
            if l == 39:
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": "c1_zb_mme", "op_name": "mme_moe13", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t, "rel_end_us": t + 95.0, "dur_us": 95.0})
            t += 95.0
            rows.append({"rank": 0, "mhz": 50.0, "host_ms": 13.4, "plan_tag": f"c1_hc_ffn_L{l}", "op_name": "dsv41_hc_mix_proj_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t, "rel_end_us": t + 16.0, "dur_us": 16.0})
            t += 16.0
            if l < 39:
                t += 8.5  # Real TP8 MoE AG tail

        with tempfile.TemporaryDirectory() as td:
            fp = pathlib.Path(td) / "win5a_synth.csv"
            mod._write_synth_csv(fp, rows)
            res = mod.analyze_csv_file(fp)

        # Prove-RED: naive (bubble - intra) is > 5.7 ms
        naive_cross_ms = (res["bubble_us"] - res["intra_plan_bubble_us"]) / 1000.0
        self.assertGreater(naive_cross_ms, 5.7)
        # Prove-GREEN: overwritten voids = 39*95 + 7*116 = 3705 + 812 = 4517 us
        self.assertTrue(res["overwritten_plan_tags_detected"])
        self.assertAlmostEqual(res["unattributed_overwritten_us"], 4517.0, places=2)
        # True cross_plan = 40*23 + 39*8.5 + 6 = 920 + 331.5 + 6 = 1257.5 us
        self.assertAlmostEqual(res["cross_plan_bubble_us"], 1257.5, places=2)
        self.assertLessEqual(res["reconciliation_err_ms"], 2e-6)

    def test_genuine_one_off_layer_plan_is_not_false_positive(self) -> None:
        """A genuine one-off unlayered plan (e.g. L4-only Engram) with tiny 6 us gaps on L0..L3
        MUST NOT trigger overwrite detection or steal gaps from cross_plan_bubble_us."""
        rows = []
        t = 0.0
        for l in range(8):
            rows.append({"rank": 0, "mhz": 50.0, "host_ms": 1.0, "plan_tag": f"c1_pre_L{l}", "op_name": "d_wqa_f8_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t, "rel_end_us": t + 60.0, "dur_us": 60.0})
            t += 60.0
            if l == 4:
                t += 5.0
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 1.0, "plan_tag": "engram_oneoff_l4", "op_name": "d_engwkv_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t, "rel_end_us": t + 140.0, "dur_us": 140.0})
                t += 140.0
                t += 5.0
            else:
                t += 6.0  # Normal tiny inter-plan transition
            rows.append({"rank": 0, "mhz": 50.0, "host_ms": 1.0, "plan_tag": f"c1_post_L{l}", "op_name": "d_wob_tp4_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t, "rel_end_us": t + 40.0, "dur_us": 40.0})
            t += 40.0
            if l < 7:
                t += 8.0
        with tempfile.TemporaryDirectory() as td:
            fp = pathlib.Path(td) / "oneoff_clean.csv"
            mod._write_synth_csv(fp, rows)
            res = mod.analyze_csv_file(fp)
        self.assertFalse(res["overwritten_plan_tags_detected"])
        self.assertEqual(res["unattributed_overwritten_ms"], 0.0)
        self.assertLessEqual(res["reconciliation_err_ms"], 2e-6)

    def test_tiny_launch_gap_not_scooped_into_overwritten(self) -> None:
        """Even when an overwritten plan exists between (A, B) in a later layer, a tiny 6 us
        genuine launch gap on an earlier layer MUST remain in cross_plan_bubble_us."""
        rows = []
        for l in range(6):
            t0 = float(l * 500.0)
            rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": f"idx_mme_4k_L{l}", "op_name": "mme_idx_dot", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t0, "rel_end_us": t0 + 50.0, "dur_us": 50.0})
            if l == 5:
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": "idx_tail_s1", "op_name": "dsv41_indexer_score_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 55.0, "rel_end_us": t0 + 85.0, "dur_us": 30.0})
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": f"c1_pre_idx_topk_L{l}", "op_name": "dsv41_indexer_topk_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 90.0, "rel_end_us": t0 + 150.0, "dur_us": 60.0})
            elif l == 2:
                # L2 skipped idx_tail -> only a 6 us genuine launch gap!
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": f"c1_pre_idx_topk_L{l}", "op_name": "dsv41_indexer_topk_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 56.0, "rel_end_us": t0 + 116.0, "dur_us": 60.0})
            else:
                # L0, L1, L3, L4 ran overwritten idx_tail -> 40 us void!
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": f"c1_pre_idx_topk_L{l}", "op_name": "dsv41_indexer_topk_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 90.0, "rel_end_us": t0 + 150.0, "dur_us": 60.0})
        with tempfile.TemporaryDirectory() as td:
            fp = pathlib.Path(td) / "tiny_gap_guard.csv"
            mod._write_synth_csv(fp, rows)
            res = mod.analyze_csv_file(fp)
        self.assertTrue(res["overwritten_plan_tags_detected"])
        # Only the 4 x 40 us voids (160 us) should be isolated; L2's 6 us gap must stay in cross_plan!
        self.assertAlmostEqual(res["unattributed_overwritten_us"], 160.0, places=2)
        self.assertLessEqual(res["reconciliation_err_ms"], 2e-6)

    def test_asymmetric_dp_cohorts_aggregation(self) -> None:
        """Pooling DP0 (active) + DP1 (attn-skip g1) ranks MUST surface active_cohort metrics."""
        dp0 = {
            "rank": 0, "span_us": 13400.0, "host_ms": 13.5, "mme_union_us": 3200.0,
            "tpc_union_us": 5500.0, "active_union_us": 7130.0, "overlap_us": 1570.0,
            "overlap_pct_min": 49.1, "overlap_pct_active": 22.0, "bubble_us": 6270.0,
            "bubble_pct_span": 46.8, "true_bubble_us": 1810.0, "true_bubble_pct_span": 13.5,
            "intra_plan_bubble_us": 110.0, "cross_plan_bubble_us": 1700.0,
            "unattributed_overwritten_us": 4460.0, "overwritten_plan_tags_detected": True,
            "reconciliation_err_ms": 0.0, "mme_b2b_le5us_cnt": 160, "mme_b2b_le5us_us": 450.0,
            "has_end0_rows": 164, "valid_events": 1226,
        }
        dp1 = dict(dp0, rank=4, active_union_us=3420.0, cross_plan_bubble_us=6100.0, unattributed_overwritten_us=3850.0)
        agg = mod.aggregate_group("dp2_tp4_test", [dp0, dp1])
        self.assertTrue(agg["asymmetric_dp_cohorts"])
        self.assertEqual(agg["active_cohort_ranks"], [0])
        self.assertAlmostEqual(agg["active_cohort_median_cross_plan_bubble_ms"], 1.700, places=3)
        self.assertAlmostEqual(agg["active_cohort_median_unattributed_overwritten_ms"], 4.460, places=3)

    def test_edge_cases_json_safety_and_backward_compat(self) -> None:
        """Cover 1-event, 1-layer, touching intervals, public detect_slot_overwrites JSON
        serializability, and legacy JSON dict compatibility in aggregate_group / markdown."""
        with tempfile.TemporaryDirectory() as td:
            # 1-event single-layer trace
            fp1 = pathlib.Path(td) / "one_event_l0.csv"
            mod._write_synth_csv(fp1, [
                {"rank": 0, "mhz": 50.0, "host_ms": 0.05, "plan_tag": "c1_pre_L0", "op_name": "d_wqa_f8_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": 10.0, "rel_end_us": 25.0, "dur_us": 15.0},
            ])
            r1 = mod.analyze_csv_file(fp1)
            self.assertFalse(r1["overwritten_plan_tags_detected"])
            self.assertEqual(r1["unattributed_overwritten_ms"], 0.0)
            self.assertLessEqual(r1["reconciliation_err_ms"], 2e-6)
            evs1, _ = mod.parse_trace_csv(fp1)
            # Public detect_slot_overwrites MUST be strictly JSON-serializable!
            json.dumps(mod.detect_slot_overwrites(evs1, 0.0, 0.0))

            # Touching intervals (zero gaps) across 4 layers
            rows_t = []
            for l in range(4):
                t0 = float(l * 100.0)
                rows_t.append({"rank": 0, "mhz": 50.0, "host_ms": 0.4, "plan_tag": f"c1_pre_L{l}", "op_name": "d_wqa_f8_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t0, "rel_end_us": t0 + 100.0, "dur_us": 100.0})
            fpt = pathlib.Path(td) / "touching.csv"
            mod._write_synth_csv(fpt, rows_t)
            rt = mod.analyze_csv_file(fpt)
            self.assertEqual(rt["bubble_us"], 0.0)
            self.assertEqual(rt["unattributed_overwritten_us"], 0.0)
            self.assertLessEqual(rt["reconciliation_err_ms"], 2e-6)
            evst, _ = mod.parse_trace_csv(fpt)
            json.dumps(mod.detect_slot_overwrites(evst, 0.0, 0.0))

        # Legacy JSON dict missing new true_bubble_us / unattributed_overwritten_us keys
        legacy = {
            "rank": 0, "span_us": 1000.0, "host_ms": 1.0, "mme_union_us": 500.0,
            "tpc_union_us": 500.0, "active_union_us": 800.0, "overlap_us": 200.0,
            "overlap_pct_min": 40.0, "overlap_pct_active": 25.0, "bubble_us": 200.0,
            "bubble_pct_span": 20.0, "intra_plan_bubble_us": 50.0, "cross_plan_bubble_us": 150.0,
            "mme_b2b_le5us_cnt": 2, "mme_b2b_le5us_us": 6.0, "has_end0_rows": 0,
            "valid_events": 10, "slot_overwrite_warning": False, "slot_overwrite": {"detected": False},
            "categories": {}, "subcategories": {}, "hc_mix_proj": {}, "multi_cat_overlap_us": 0.0,
            "wave3_top5_knives": [],
        }
        agg_legacy = mod.aggregate_group("legacy_grp", [legacy])
        self.assertAlmostEqual(agg_legacy["median_true_bubble_ms"], 0.200, places=3)
        self.assertEqual(agg_legacy["median_unattributed_overwritten_ms"], 0.0)
        md_legacy = mod.format_markdown_report([agg_legacy])
        self.assertIn("legacy_grp", md_legacy)

    def test_o1b_two_hop_and_o3_layer_scoping(self) -> None:
        """Verify O1b catches 2-hop aliased-plan voids (e.g. idx_unpack_s3 -> topk_L20)
        and Rule O3 is scoped to its enclosing layer without cross-layer leakage."""
        rows = []
        for l in range(6):
            t0 = float(l * 500.0)
            rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": f"c1_pre_idx_a_L{l}", "op_name": "d_wqa_f8_t6", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t0, "rel_end_us": t0 + 30.0, "dur_us": 30.0})
            if l in (0, 1, 2):
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": f"idx_unpack_s{l}", "op_name": "dsv41_idx_unpack", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 35.0, "rel_end_us": t0 + 45.0, "dur_us": 10.0})
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": f"idx_mme_4k_L{l}", "op_name": "mme_idx_dot", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t0 + 50.0, "rel_end_us": t0 + 110.0, "dur_us": 60.0})
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": f"c1_pre_idx_topk_L{l}", "op_name": "dsv41_indexer_topk_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 115.0, "rel_end_us": t0 + 165.0, "dur_us": 50.0})
            elif l == 3:
                # idx_mme_4k_L3 was aliased/overwritten at L5! Leaves a 65 us void between idx_unpack_s3 & topk_L3!
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": "idx_unpack_s3", "op_name": "dsv41_idx_unpack", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 35.0, "rel_end_us": t0 + 45.0, "dur_us": 10.0})
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": "c1_pre_idx_topk_L3", "op_name": "dsv41_indexer_topk_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 110.0, "rel_end_us": t0 + 160.0, "dur_us": 50.0})
            elif l == 5:
                # Aliased idx_mme_4k_L3 lands in L5!
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": "idx_mme_4k_L3", "op_name": "mme_idx_dot", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t0 + 35.0, "rel_end_us": t0 + 95.0, "dur_us": 60.0})
                rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": "c1_pre_idx_topk_L5", "op_name": "dsv41_indexer_topk_gaudi2", "is_mme": 0, "has_end": 1, "stage": 0, "rel_start_us": t0 + 100.0, "rel_end_us": t0 + 150.0, "dur_us": 50.0})
            rows.append({"rank": 0, "mhz": 50.0, "host_ms": 3.0, "plan_tag": f"c1_pre_idx_b_L{l}", "op_name": "d_att_qk", "is_mme": 1, "has_end": 1, "stage": 0, "rel_start_us": t0 + 200.0, "rel_end_us": t0 + 260.0, "dur_us": 60.0})
        with tempfile.TemporaryDirectory() as td:
            fp = pathlib.Path(td) / "o1b_test.csv"
            mod._write_synth_csv(fp, rows)
            res = mod.analyze_csv_file(fp)
        self.assertTrue(res["overwritten_plan_tags_detected"])
        rules = {b["rule"] for b in res["unattributed_overwritten_breakdown"]}
        self.assertIn("O1b_2hop_interposed_overwritten", rules)
        self.assertLessEqual(res["reconciliation_err_ms"], 2e-6)


if __name__ == "__main__":
    unittest.main()
