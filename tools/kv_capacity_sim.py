#!/usr/bin/env python3
"""Phase 4A W0.6 Track 0+ Offline Simulator (<200 lines, pure stdlib; ICD-1/3/4 compliant).
S-1: 2,397-page idx_k pool (544 KiB/page, +4 margin) LIFO vs lowest-bit bitset D2D evac & 10s wait.
S-2: CL-1 asymmetric FB96 hysteresis (A>16 up / A<=14 N_down down) & CL-2 PCIe/Miss EMA backpressure.
S-3: Phase 4B moe_hot: static L0..hbmL-1 -> 40L global dynamic conversion (0 extra HBM) + additive sweep.
"""
from __future__ import annotations
import argparse, glob, json, math, pathlib, random
from typing import Any

POOL_PAGES, BORROW_512K, BORROW_1M = 2397, 687, 1364
DELTA_EXP_B = (4608 * 5120 + 5120 * 2304) - (4608 * 2560 + 4608 * 160 + 5120 * 1152 + 5120 * 72)
GIB = float(1 << 30)


def pages_for_seq(seq_len: int) -> int:
    return 3 * (((seq_len + 1) // 2 + 8191) // 8192) + ((seq_len + 8191) // 8192) + 4


def sample_agent_len(rng: random.Random) -> int:
    u = rng.random()  # Multi-turn Agent C32 mix (mean ~114K -> ~41 pages/slot)
    return rng.randint(24576, 98304) if u < 0.45 else (rng.randint(98305, 196608) if u < 0.88 else rng.randint(196609, 262144))


def sim_s1_pool(max_slots: int = 32, steps: int = 6000, seed: int = 42) -> dict[str, Any]:
    out: dict[str, Any] = {"pool_pages": POOL_PAGES, "pages_128k": pages_for_seq(131072), "pages_512k": pages_for_seq(524288), "pages_1m": pages_for_seq(1048576), "borrow_512k_pages": BORROW_512K, "borrow_1m_pages": BORROW_1M, "allocators": {}}
    for mode in ("lifo", "lowest_bitset"):
        rng, free_stk, used = random.Random(seed), list(range(POOL_PAGES - 1, -1, -1)), bytearray(POOL_PAGES)
        slots: dict[int, tuple[list[int], int]] = {}
        ev512, ev1m, span_r, w512, w1m, used_now, peak_used, sid = [], [], [], [], [], 0, 0, 0
        for t in range(steps):
            for k in list(slots.keys()):
                pgs, rem = slots[k]
                if rem <= 1:
                    del slots[k]; used_now -= len(pgs)
                    for p in pgs:
                        used[p] = 0
                        if mode == "lifo": free_stk.append(p)
                else:
                    slots[k] = (pgs, rem - 1)
            while len(slots) < max_slots:
                need = pages_for_seq(sample_agent_len(rng))
                if used_now + need > POOL_PAGES: break
                if mode == "lifo":
                    pgs = [free_stk.pop() for _ in range(need)]
                    for p in pgs: used[p] = 1
                else:
                    pgs = []
                    for p in range(POOL_PAGES):
                        if not used[p]:
                            used[p] = 1; pgs.append(p)
                            if len(pgs) == need: break
                slots[sid], sid, used_now = (pgs, rng.randint(50, 250)), sid + 1, used_now + need
            peak_used = max(peak_used, used_now)
            if t >= 600 and t % 40 == 0 and used_now > 0:
                ev512.append(sum(used[POOL_PAGES - BORROW_512K:]))
                ev1m.append(sum(used[POOL_PAGES - BORROW_1M:]))
                span_r.append((max(i for i in range(POOL_PAGES) if used[i]) + 1) / used_now)
                rem_pg = sorted((rem, len(pgs)) for pgs, rem in slots.values())
                for need_tot, wl in ((BORROW_512K + pages_for_seq(524288), w512), (BORROW_1M + pages_for_seq(1048576), w1m)):
                    df, ws = used_now + need_tot - POOL_PAGES, 0
                    for rem, npg in rem_pg:
                        if df <= 0: break
                        df -= npg; ws = rem
                    wl.append(round(ws * 0.08, 3))
        ev512.sort(); ev1m.sort(); w512.sort(); w1m.sort()
        m512, m1m = sum(ev512) / max(1, len(ev512)), sum(ev1m) / max(1, len(ev1m))
        out["allocators"][mode] = {
            "peak_used_pages": peak_used, "peak_util_pct": round(100.0 * peak_used / POOL_PAGES, 1),
            "span_over_used_mean": round(sum(span_r) / max(1, len(span_r)), 3),
            "evac_512k_mean_pages": round(m512, 1), "evac_512k_p95_pages": ev512[int(0.95 * len(ev512))],
            "evac_512k_d2d_mib": round(m512 * 544.0 / 1024.0, 2),
            "evac_1m_mean_pages": round(m1m, 1), "evac_1m_p95_pages": ev1m[int(0.95 * len(ev1m))],
            "evac_1m_d2d_mib": round(m1m * 544.0 / 1024.0, 2),
            "burst_512k_wait_p95_s": w512[int(0.95 * len(w512))], "burst_512k_timeout_gt10s_pct": round(100.0 * sum(x > 10.0 for x in w512) / len(w512), 2),
            "burst_1m_wait_p95_s": w1m[int(0.95 * len(w1m))], "burst_1m_timeout_gt10s_pct": round(100.0 * sum(x > 10.0 for x in w1m) / len(w1m), 2),
        }
    return out


def _np2(n: int) -> int:
    return next((b for b in (1, 2, 4, 8, 16, 32) if n <= b), 32)


def sim_s2_cl1_ndown(seed: int = 7, steps: int = 20000) -> list[dict[str, Any]]:
    rng, trace, cur = random.Random(seed), [], 14.0
    for t in range(steps):
        cur = 0.80 * cur + 0.20 * (16.0 + 10.0 * math.sin(2.0 * math.pi * t / 400.0) + rng.gauss(0.0, 3.5))
        trace.append(max(1, min(32, int(round(cur)))))
    rows = []
    for n_down in (1, 2, 4, 8, 16, 32):
        split, low_streak, switches, wastes, ex_w, wtrig, wcnt = False, 0, 0, [], [], 0, 0
        for t, a in enumerate(trace):
            if not split and a > 16: split, low_streak, switches = True, 0, switches + 1
            elif split:
                if a <= 14:  # ICD-3 CL-1 asymmetric hysteresis: scale down only when A<=14 for N_down steps
                    low_streak += 1
                    if low_streak >= n_down: split, low_streak, switches = False, 0, switches + 1
                else:
                    low_streak = 0
            bc, oc = (32 if split else _np2(a)), _np2(a)
            w = (bc - a) / float(bc)
            wastes.append(w); ex_w.append(max(0.0, w - (oc - a) / float(oc)))
            if t >= 63 and (t + 1) % 64 == 0:
                wcnt += 1
                if (sum(wastes[-64:]) / 64.0) > 0.15: wtrig += 1
        rows.append({"N_down": n_down, "scale_down_threshold_A": 14, "switches_per_1k_steps": round(switches * 1000.0 / steps, 2),
                     "mean_mask_waste_pct": round(100.0 * sum(wastes) / steps, 2), "excess_hysteresis_waste_pct": round(100.0 * sum(ex_w) / steps, 3),
                     "stage_b_gt15pct_window_rate_pct": round(100.0 * wtrig / max(1, wcnt), 2)})
    return rows


def sim_s2_cl2_pcie_miss(rate_scale: float = 1.0, steps: int = 8000, seed: int = 19) -> list[dict[str, Any]]:
    # ICD-3 CL-2: alpha=0.15 EMA on miss_rate & pcie_frac; enter (>th_hi && pcie>3.5%), exit (<th_lo || pcie<2.0%), cap=15s
    rows, dt_s = [], 0.065
    for th_hi, th_lo in ((0.25, 0.15), (0.20, 0.12), (0.20, 0.10), (0.18, 0.10), (0.15, 0.08), (0.12, 0.06)):
        rng, active, queue, throttled = random.Random(seed), [], [], False
        miss_ema, pcie_ema, flips, forced, waits, pcies, throt_s = 0.08, 0.015, 0, 0, [], [], 0
        for s in range(steps):
            t = s * dt_s
            active = [e for e in active if e > t]
            if rng.random() < (2.8 if ((s // 300) % 2 == 0) else 1.2) * rate_scale * dt_s: queue.append(t)
            n_act, bmult = len(active), (1.35 if ((s // 300) % 2 == 0) else 0.90)
            miss_now = min(0.45, max(0.03, 0.055 + 0.0052 * n_act * bmult + rng.gauss(0.0, 0.015)))
            pcie_now = min(0.18, max(0.004, 0.004 + 0.0055 * n_act * miss_now))
            miss_ema, pcie_ema = 0.15 * miss_now + 0.85 * miss_ema, 0.15 * pcie_now + 0.85 * pcie_ema
            pcies.append(pcie_now)
            if not throttled and (miss_ema > th_hi and pcie_ema > 0.035): throttled, flips = True, flips + 1
            elif throttled and (miss_ema < th_lo or pcie_ema < 0.020): throttled, flips = False, flips + 1
            if throttled: throt_s += 1
            while queue and len(active) < 32:
                w = t - queue[0]
                if throttled and w < 15.0: break
                if throttled and w >= 15.0: forced += 1
                queue.pop(0); waits.append(w); active.append(t + rng.uniform(6.0, 14.0))
                if throttled: break
        waits.sort(); pcies.sort()
        rows.append({"theta_hi": th_hi, "theta_lo": th_lo, "flips_per_1k_steps": round(flips * 1000.0 / steps, 2),
                     "throttled_pct": round(100.0 * throt_s / steps, 2), "mean_pcie_frac_pct": round(100.0 * sum(pcies) / len(pcies), 2),
                     "p99_pcie_frac_pct": round(100.0 * pcies[int(0.99 * len(pcies))], 2),
                     "wait_p99_s": round(waits[int(0.99 * len(waits))], 3) if waits else 0.0, "forced_admits_15s_cap": forced})
    return rows


def sim_s3_moe_hot(hist_paths: list[str]) -> dict[str, Any]:
    if not hist_paths: return {"status": "NO_HIST_FILES"}
    hists = [json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in hist_paths]
    out: dict[str, Any] = {"files": hist_paths, "num_ranks": len(hists), "static_vs_40L_dynamic": {}, "additive_sram_layers": {}}
    for hbmL in (6, 7):
        conv_r, add_r = [], []
        for h in hists:
            e_loc, layers, all_e, sram_e, th40, ta40, sth, sta, ths, tas = int(h["e_loc"]), h["layers"], [], [], 0, 0, 0, 0, 0, 0
            for l, lay in enumerate(layers):
                lh, la = lay["decode_token_hits"], lay["decode_active_steps"]
                for e in range(min(e_loc, len(lh))):
                    hv, av = int(lh[e]), int(la[e])
                    th40 += hv; ta40 += av; all_e.append((hv, av))
                    if l < hbmL: sth += hv; sta += av
                    else: ths += hv; tas += av; sram_e.append((hv, av))
            all_e.sort(key=lambda x: x[1], reverse=True); k_eq = hbmL * e_loc
            conv_r.append((100.0 * sth / max(1, th40), 100.0 * sum(x[0] for x in all_e[:k_eq]) / max(1, th40),
                           100.0 * sta / max(1, ta40), 100.0 * sum(x[1] for x in all_e[:k_eq]) / max(1, ta40)))
            sram_e.sort(key=lambda x: x[1], reverse=True)
            add_r.append([(bg, k := min(len(sram_e), int((bg * GIB) // DELTA_EXP_B)),
                           100.0 * sum(x[0] for x in sram_e[:k]) / max(1, ths),
                           100.0 * sum(x[1] for x in sram_e[:k]) / max(1, tas)) for bg in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)])
        n = len(conv_r); st_h, dy_h, st_a, dy_a = [sum(r[i] for r in conv_r) / n for i in range(4)]
        out["static_vs_40L_dynamic"][str(hbmL)] = {
            "equal_hbm_slots_per_rank": hbmL * int(hists[0]["e_loc"]), "equal_hbm_gib": round(hbmL * int(hists[0]["e_loc"]) * DELTA_EXP_B / GIB, 3),
            "static_L0_hbmL_token_cov_pct": round(st_h, 2), "dynamic_40L_token_cov_pct": round(dy_h, 2), "delta_token_cov_pp": round(dy_h - st_h, 2),
            "static_L0_hbmL_sram_dma_avoided_pct": round(st_a, 2), "dynamic_40L_sram_dma_avoided_pct": round(dy_a, 2), "delta_sram_dma_avoided_pp": round(dy_a - st_a, 2),
        }
        out["additive_sram_layers"][str(hbmL)] = [{
            "budget_gib": add_r[0][i][0], "hot_experts_per_rank": add_r[0][i][1],
            "mean_token_hit_cov_pct": round(sum(r[i][2] for r in add_r) / n, 2),
            "mean_sram_dma_reduction_pct": round(sum(r[i][3] for r in add_r) / n, 2),
        } for i in range(len(add_r[0]))]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 4A Track 0+ Offline Simulator (S-1 / S-2 / S-3)")
    ap.add_argument("--moe-hist", default="", help="Glob pattern for .r*.moe_hist.json files")
    ap.add_argument("--out", default="", help="Optional JSON report path")
    args = ap.parse_args()
    rep = {"S1_idx_pool_fragmentation": sim_s1_pool(), "S2_cl1_ndown_calibration": sim_s2_cl1_ndown(),
           "S2_cl2_pcie_miss_nominal": sim_s2_cl2_pcie_miss(1.0), "S2_cl2_pcie_miss_overload_1_25x": sim_s2_cl2_pcie_miss(1.25),
           "S3_phase4b_moe_hot": sim_s3_moe_hot(sorted(glob.glob(args.moe_hist)) if args.moe_hist else [])}
    txt = json.dumps(rep, indent=2)
    if args.out: pathlib.Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
