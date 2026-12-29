#!/usr/bin/env python3
"""L1/L2 Identical-Prompt Batch-Invariance Gate (C4 & C16 at T=0.0).

Verifies:
  1) All C concurrent identical-prompt streams (C=4, C=16) generate 100% identical greedy token IDs.
  2) Decode-vs-Prefill teacher-forced max_gap <= 1.5 across streams (default tol=1.5).
  3) Logs prefix/exact parity against a solo C=1 baseline.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import sys
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_ppl_logprob as ep  # noqa: E402


DEFAULT_PROMPT = (
    "Write a concise, self-contained C++20 implementation of a lock-free SPSC ring buffer "
    "with acquire/release atomics and power-of-two capacity masking, then explain why false "
    "sharing can occur between head and tail indices and how alignas(64) prevents it."
)


def run_batch_case(base_url: str, model: str, prompt_ids: list[int], concurrency: int,
                   max_tokens: int, c1_ref_ids: list[int], tol_max_gap: float,
                   tol_dlp: float) -> dict[str, Any]:
    gens: list[tuple[list[int], list[float]] | None] = [None] * concurrency
    t0 = time.perf_counter()

    def _one(idx: int) -> tuple[int, tuple[list[int], list[float]]]:
        return idx, ep.generate_with_logprobs(base_url, model, prompt_ids, max_tokens)

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(_one, i) for i in range(concurrency)]
        for fut in concurrent.futures.as_completed(futs):
            idx, res = fut.result()
            gens[idx] = res
    elapsed = time.perf_counter() - t0

    seqs = [tuple(item[0]) for item in gens if item is not None]
    assert len(seqs) == concurrency
    unique_seqs = len(set(seqs))
    exact_stream_parity = (unique_seqs == 1)

    first_diff_idx = None
    if not exact_stream_parity:
        ref = seqs[0]
        for s in seqs[1:]:
            for k in range(min(len(ref), len(s))):
                if ref[k] != s[k]:
                    if first_diff_idx is None or k < first_diff_idx:
                        first_diff_idx = k
                    break

    c1_match_len = 0
    for a, b in zip(c1_ref_ids, seqs[0]):
        if a != b:
            break
        c1_match_len += 1
    c1_exact = (list(seqs[0][: len(c1_ref_ids)]) == c1_ref_ids[: len(seqs[0])])

    # Score teacher-forced prompt_logprobs once per unique token sequence, then compare every stream's decode lps.
    tf_cache: dict[tuple[int, ...], list[dict[str, Any] | None]] = {}
    for seq in set(seqs):
        tf_cache[seq] = ep.score_prompt_logprobs(base_url, model, prompt_ids + list(seq), level=1)

    max_gap = 0.0
    worst_abs_dlp = 0.0
    total_tok = 0
    sum_dlp = 0.0
    off_argmax = 0
    for item in gens:
        assert item is not None
        gen_ids, dec_lps = item
        pl = tf_cache[tuple(gen_ids)]
        for k, (tid, dlp) in enumerate(zip(gen_ids, dec_lps)):
            entry = pl[len(prompt_ids) + k]
            if not entry or str(tid) not in entry:
                raise RuntimeError(f"missing prompt_logprob at offset {k} token={tid}")
            info = entry[str(tid)]
            plp = float(info["logprob"])
            rk = int(info["rank"])
            top_lp = max(float(v["logprob"]) for v in entry.values())
            gap = max(0.0, top_lp - plp)
            d = abs(dlp - plp)
            sum_dlp += d
            worst_abs_dlp = max(worst_abs_dlp, d)
            if rk != 1:
                off_argmax += 1
                max_gap = max(max_gap, gap)
            total_tok += 1

    mean_abs_dlp = sum_dlp / max(1, total_tok)
    passed = (total_tok > 0) and exact_stream_parity and (max_gap <= tol_max_gap) and (mean_abs_dlp <= tol_dlp)
    return {
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "seconds": round(elapsed, 2),
        "unique_sequences": unique_seqs,
        "exact_stream_parity": exact_stream_parity,
        "first_stream_diff_pos": first_diff_idx,
        "c1_prefix_match_tokens": c1_match_len,
        "c1_exact_parity": c1_exact,
        "seq0_tokens": list(seqs[0]),
        "tokens_checked": total_tok,
        "mean_abs_dlp": round(mean_abs_dlp, 6),
        "worst_abs_dlp": round(worst_abs_dlp, 6),
        "off_argmax_count": off_argmax,
        "max_gap": round(max_gap, 4),
        "passed": passed,
    }


def run_swiss_cheese_case(base_url: str, model: str, prompt_ids: list[int],
                          short_tokens: int, long_tokens: int,
                          c1_ref_ids: list[int], tol_max_gap: float,
                          tol_dlp: float, concurrency: int = 16) -> dict[str, Any]:
    gens: list[tuple[list[int], list[float]] | None] = [None] * concurrency
    t0 = time.perf_counter()

    def _one(idx: int) -> tuple[int, tuple[list[int], list[float]]]:
        mt = short_tokens if (idx % 2 == 0) else long_tokens
        return idx, ep.generate_with_logprobs(base_url, model, prompt_ids, mt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(_one, i) for i in range(concurrency)]
        for fut in concurrent.futures.as_completed(futs):
            idx, res = fut.result()
            gens[idx] = res
    elapsed = time.perf_counter() - t0

    even_seqs = [tuple(gens[i][0]) for i in range(0, concurrency, 2)]  # type: ignore[index]
    odd_seqs = [tuple(gens[i][0]) for i in range(1, concurrency, 2)]   # type: ignore[index]
    unique_odd_seqs = len(set(odd_seqs))
    odd_parity = (unique_odd_seqs == 1)
    even_prefix_ok = all(list(es) == list(odd_seqs[0][: len(es)]) for es in even_seqs)
    c1_match_len = 0
    for a, b in zip(c1_ref_ids, odd_seqs[0]):
        if a != b:
            break
        c1_match_len += 1
    c1_odd_exact = (list(odd_seqs[0][: len(c1_ref_ids)]) == c1_ref_ids[: len(odd_seqs[0])])

    tf_cache: dict[tuple[int, ...], list[dict[str, Any] | None]] = {}
    for seq in set(odd_seqs):
        tf_cache[seq] = ep.score_prompt_logprobs(base_url, model, prompt_ids + list(seq), level=1)

    max_gap = 0.0
    worst_abs_dlp = 0.0
    total_tok = 0
    sum_dlp = 0.0
    off_argmax = 0
    for i in range(1, concurrency, 2):
        item = gens[i]
        assert item is not None
        gen_ids, dec_lps = item
        pl = tf_cache[tuple(gen_ids)]
        for k, (tid, dlp) in enumerate(zip(gen_ids, dec_lps)):
            entry = pl[len(prompt_ids) + k]
            if not entry or str(tid) not in entry:
                raise RuntimeError(f"missing prompt_logprob at offset {k} token={tid}")
            info = entry[str(tid)]
            plp = float(info["logprob"])
            rk = int(info["rank"])
            top_lp = max(float(v["logprob"]) for v in entry.values())
            gap = max(0.0, top_lp - plp)
            d = abs(dlp - plp)
            sum_dlp += d
            worst_abs_dlp = max(worst_abs_dlp, d)
            if rk != 1:
                off_argmax += 1
                max_gap = max(max_gap, gap)
            total_tok += 1

    mean_abs_dlp = sum_dlp / max(1, total_tok)
    passed = (total_tok > 0) and odd_parity and even_prefix_ok and (max_gap <= tol_max_gap) and (mean_abs_dlp <= tol_dlp)
    return {
        "name": f"SWISS_CHEESE_C{concurrency}",
        "concurrency": concurrency,
        "even_max_tokens": short_tokens,
        "odd_max_tokens": long_tokens,
        "seconds": round(elapsed, 2),
        "unique_odd_sequences": unique_odd_seqs,
        "odd_stream_parity": odd_parity,
        "even_prefix_ok": even_prefix_ok,
        "c1_prefix_match_tokens": c1_match_len,
        "c1_odd_exact_parity": c1_odd_exact,
        "tokens_checked": total_tok,
        "mean_abs_dlp": round(mean_abs_dlp, 6),
        "worst_abs_dlp": round(worst_abs_dlp, 6),
        "off_argmax_count": off_argmax,
        "max_gap": round(max_gap, 4),
        "passed": passed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Identical-Prompt T=0 Batch-Invariance & Tail/Hole Gate")
    ap.add_argument("--url", default="http://127.0.0.1:18081")
    ap.add_argument("--concurrencies", default="3,4,7,8,15,16")
    ap.add_argument("--max-tokens-c4", type=int, default=160)
    ap.add_argument("--max-tokens-c16", type=int, default=96)
    ap.add_argument("--swiss-cheese", action="store_true", default=True)
    ap.add_argument("--no-swiss-cheese", dest="swiss_cheese", action="store_false")
    ap.add_argument("--swiss-cheese-concurrencies", default="16")
    ap.add_argument("--tol-max-gap", type=float, default=1.5)
    ap.add_argument("--tol-dlp", type=float, default=0.035)
    ap.add_argument("--require-c1-parity", action="store_true")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    if not concurrencies or any(c <= 0 for c in concurrencies):
        raise SystemExit(f"FATAL: --concurrencies {args.concurrencies!r} must contain >=1 positive integer")

    model = ep.get_model_name(args.url)
    prompt_ids = ep.tokenize_chat(args.url, args.prompt)
    c1_ids, _ = ep.generate_with_logprobs(args.url, model, prompt_ids, args.max_tokens_c4)

    cases = []
    all_pass = True
    full_ref_by_c: dict[int, list[int]] = {}
    for c in concurrencies:
        mt = args.max_tokens_c4 if c == 4 else args.max_tokens_c16
        res = run_batch_case(
            args.url, model, prompt_ids, c, mt, c1_ids, args.tol_max_gap, args.tol_dlp
        )
        if args.require_c1_parity and not res["c1_exact_parity"]:
            res["passed"] = False
        full_ref_by_c[c] = res.pop("seq0_tokens")
        cases.append(res)
        all_pass = all_pass and res["passed"]
        print(
            f"[batch_invariance C={c:2d}] unique_seqs={res['unique_sequences']}/{c} "
            f"c1_prefix={res['c1_prefix_match_tokens']}/{mt} "
            f"mean|dlp|={res['mean_abs_dlp']:.6f} off_argmax={res['off_argmax_count']} "
            f"max_gap={res['max_gap']:.4f} -> {'PASS' if res['passed'] else 'FAIL'}",
            flush=True,
        )

    if not cases:
        raise SystemExit(f"FATAL: --concurrencies {args.concurrencies!r} produced 0 test cases")
    # Compare B-1 / folded tail empty-slot cases against their bucket full and C=16.
    tail_comparisons = []
    for tail_c, full_c in ((3, 4), (7, 8), (15, 16), (17, 32), (24, 32), (31, 32), (33, 64), (48, 64), (63, 64)):
        if tail_c not in full_ref_by_c:
            continue
        a = full_ref_by_c[tail_c]
        entry: dict[str, Any] = {"tail_concurrency": tail_c, "bucket_full_concurrency": full_c}
        if full_c in full_ref_by_c:
            b = full_ref_by_c[full_c]
            n = min(len(a), len(b))
            match_tok = (a[:n] == b[:n])
            pref = 0
            for x, y in zip(a[:n], b[:n]):
                if x != y:
                    break
                pref += 1
            entry["vs_bucket_full"] = {"prefix_match": pref, "compared": n, "exact": match_tok}
            print(
                f"[tail_vs_full C={tail_c:2d} vs C={full_c:2d}] prefix_match={pref}/{n} exact={match_tok}",
                flush=True,
            )
        if 16 in full_ref_by_c and full_c != 16:
            c16 = full_ref_by_c[16]
            n16 = min(len(a), len(c16))
            match16 = (a[:n16] == c16[:n16])
            pref16 = 0
            for x, y in zip(a[:n16], c16[:n16]):
                if x != y:
                    break
                pref16 += 1
            entry["vs_c16"] = {"prefix_match": pref16, "compared": n16, "exact": match16}
            print(
                f"[tail_vs_c16  C={tail_c:2d} vs C=16] prefix_match={pref16}/{n16} exact={match16}",
                flush=True,
            )
        tail_comparisons.append(entry)

    if args.swiss_cheese:
        sc_concs = [int(x.strip()) for x in args.swiss_cheese_concurrencies.split(",") if x.strip()]
        for sc_c in sc_concs:
            sc_res = run_swiss_cheese_case(
                args.url, model, prompt_ids, 16, args.max_tokens_c4,
                c1_ids, args.tol_max_gap, args.tol_dlp, concurrency=sc_c,
            )
            if args.require_c1_parity and not sc_res["c1_odd_exact_parity"]:
                sc_res["passed"] = False
            cases.append(sc_res)
            all_pass = all_pass and sc_res["passed"]
            print(
                f"[swiss_cheese C={sc_c:2d} (even=16,odd={args.max_tokens_c4})] odd_uniq={sc_res['unique_odd_sequences']}/{sc_c // 2} "
                f"even_pref={sc_res['even_prefix_ok']} c1_prefix={sc_res['c1_prefix_match_tokens']}/{args.max_tokens_c4} "
                f"mean|dlp|={sc_res['mean_abs_dlp']:.6f} off_argmax={sc_res['off_argmax_count']} "
                f"max_gap={sc_res['max_gap']:.4f} -> {'PASS' if sc_res['passed'] else 'FAIL'}",
                flush=True,
            )

    report = {
        "url": args.url,
        "model": model,
        "prompt_tokens": len(prompt_ids),
        "tol_max_gap": args.tol_max_gap,
        "tol_dlp": args.tol_dlp,
        "cases": cases,
        "tail_comparisons": tail_comparisons,
        "passed": all_pass,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"eval_batch_invariance: {'ALL PASS' if all_pass else 'FAILED'}", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
