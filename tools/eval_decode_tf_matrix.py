#!/usr/bin/env python3
"""Automated C1/C2/C4/C8/C16 DECODE-TF + LONG-TF Matrix Regression Gate."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_ppl_logprob as ep  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="C1/C2/C4/C8/C16 DECODE-TF + LONG-TF Matrix Gate")
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--oracle", default="/dev/shm/g2m/oracle_ppl_bf16_v41.json")
    ap.add_argument("--oracle-mxfp8", default="/dev/shm/g2m/oracle_ppl_mxfp8_v41.json")
    ap.add_argument("--include-ppl", action="store_true", help="Also run 1536-token PPL vs BF16 oracle")
    ap.add_argument("--long-prefix", type=int, default=540)
    ap.add_argument("--tol-short-dlp", type=float, default=0.025)
    ap.add_argument("--tol-short-off-pct", type=float, default=2.0)
    ap.add_argument("--tol-long-dlp", type=float, default=0.045)
    ap.add_argument("--tol-long-off-pct", type=float, default=7.0)
    ap.add_argument("--tol-max-gap", type=float, default=2.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model = ep.get_model_name(args.url)
    short_prompts = [ep.tokenize_chat(args.url, p) for p in ep.DECODE_TF_PROMPTS]
    with open(args.oracle, "r", encoding="utf-8") as f:
        long_src = [int(x) for x in json.load(f)["ids"][: args.long_prefix]]

    report: dict[str, Any] = {"url": args.url, "model": model, "matrix": []}
    all_ok = True

    if args.include_ppl:
        ppl_res = ep.run_ppl_suite(
            args.url, model, args.oracle, args.oracle_mxfp8, None, 0.015, 0.045, 2.0
        )
        report["ppl"] = ppl_res
        all_ok = all_ok and bool(ppl_res["passed"])
        bf = ppl_res.get("vs_bf16_oracle", {})
        print(
            f"  [PPL_1536] server_ppl={bf.get('server_ppl')} oracle={bf.get('oracle_ppl')} "
            f"delta={bf.get('delta_ppl')} mean|dlp|={bf.get('mean_abs_dlp')} "
            f"argmax_off={bf.get('argmax_mismatch_count')} -> {'PASS' if ppl_res['passed'] else 'FAIL'}",
            flush=True,
        )

    def repeat_to(lst: list[list[int]], n: int) -> list[list[int]]:
        return [lst[i % len(lst)] for i in range(n)]

    schedule = [
        ("SHORT_C1",  repeat_to(short_prompts, 1),  160, 1,  args.tol_short_dlp, args.tol_short_off_pct),
        ("SHORT_C2",  repeat_to(short_prompts, 2),  160, 2,  args.tol_short_dlp, args.tol_short_off_pct),
        ("SHORT_C4",  repeat_to(short_prompts, 4),  160, 4,  args.tol_short_dlp, args.tol_short_off_pct),
        ("SHORT_C8",  repeat_to(short_prompts, 8),  128, 8,  args.tol_short_dlp, args.tol_short_off_pct),
        ("SHORT_C16", repeat_to(short_prompts, 16), 96,  16, args.tol_short_dlp, args.tol_short_off_pct),
        ("LONG_C1",   [long_src] * 1,  120, 1,  args.tol_long_dlp, args.tol_long_off_pct),
        ("LONG_C2",   [long_src] * 2,  120, 2,  args.tol_long_dlp, args.tol_long_off_pct),
        ("LONG_C4",   [long_src] * 4,  120, 4,  args.tol_long_dlp, args.tol_long_off_pct),
        ("LONG_C8",   [long_src] * 8,  96,  8,  args.tol_long_dlp, args.tol_long_off_pct),
        ("LONG_C16",  [long_src] * 16, 80,  16, args.tol_long_dlp, args.tol_long_off_pct),
    ]

    for name, plist, mt, c, td, ta in schedule:
        res = ep.eval_decode_vs_prefill(args.url, model, plist, mt, c, td, ta, args.tol_max_gap)
        ok = bool(res["passed"])
        all_ok = all_ok and ok
        report["matrix"].append({"name": name, "concurrency": c, "max_tokens": mt, **res})
        print(
            f"  [{name:<9}] tok={res['tokens']:4d} mean|dlp|={res['mean_abs_dlp']:.6f} "
            f"off_argmax={res['off_argmax_count']}/{res['tokens']} ({res['off_argmax_pct']:.2f}%) "
            f"max_gap={res['max_gap']:.4f} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )

    report["passed"] = all_ok
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"eval_decode_tf_matrix: {'ALL 10 MATRIX CASES PASS' if all_ok else 'FAILED'}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
