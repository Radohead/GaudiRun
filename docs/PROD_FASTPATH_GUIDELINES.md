# Production Fast-Path Governance Guidelines (Lab Benchmarks vs. Real-World Serving)

> **Status: v2.1.0** (Updated with verified v2.1.0 results: `SmartDynK` 5-anchor `4K–512K` recalibration & Prompt-Lookup cap removal, phase-aware `<think>` vs. structured `tool_calls` speculation, non-256-aligned cache-hit SP4 prefill cliff fix, `/health` `prefilling_requests` visibility, `avg_act_dec` / `pf_stolen_ms` decode-interval telemetry, and `--server-role` benchmark isolation.)  
> Related: [CONTRIBUTING.md](../CONTRIBUTING.md) · `tools/eval_prod_agent_gate.py` · `include/g2m/serving_slowpath_alerts.hpp` · `include/g2m/dsv41_control_laws.hpp`

---

## 1. Why Lab Peak Throughput Diverges from Production Performance

Single-stream greedy (`T=0`) micro-benchmarks validate hardware roofline efficiency, but real multi-stream coding-agent deployments exhibit radically different operating characteristics:
- **`>=95%`** of requests carry `tools` / JSON Schema (Guided Decoding active on almost every step);
- **`~97%`** use stochastic sampling (`T in [0.8, 1.0]`, `top_p=1.0`), with `T=0` representing `<1%`;
- **`~60%`** of generated tokens fall inside high-entropy `<think>` reasoning segments (inherently lower speculative acceptance than structured JSON/tool output);
- Prompt lengths cluster heavily at **`64K–400K+`**, interleaved with short `<64K` follow-ups and concurrent shared prefixes whose cached boundaries frequently land on **non-256-aligned even positions** (`~69%` of cache hits during multi-turn bursts);
- **`~20%`** of in-flight streams are cancelled/aborted mid-generation by clients.

### 1.1 Structural Fast-Path Recovery (`[Measured]`)
Eliminating silent slow-path fallbacks under this real profile produced an immediate step-function jump on live 4-card (`TP4×EP4`, `1M`) multi-stream traffic:
- **3-stream decode**: `p50 30.0 → 67.4 tok/s (+124.7%, max 115.5 tok/s)`
- **4-stream decode**: `p50 25.1 → 50.8 tok/s (+102.4%)`
- **Step latency & acceptance**: `step_ms 47.4 → 32.8 ms (-30.7%)`, `tok/slot-step 2.65 → 3.69 (+39.2%)`, `ITL max 755.0 → 43.7 ms (-94.2%)`
- **Fast-path activation**: Host-table `::pread()` syscalls `~1.79e8 → 0` (`resident_mmap`, `gather p99 558.5 → 95.8 us`); Guided fast-accept `0% → ~100%`; short-request `qwait_p50` `7.2–32.6 ms`; prefix hit `93.87%` with `0` skipped unpins; SCAL `code_pool` `63.95 / 85.00 MiB (ev=0)`.  
*(Note: average concurrency differed between observation windows [`avg_slots 2.78 → 1.65`]; same-concurrency 3-stream/4-stream buckets and per-step latency confirm the direct structural gain.)*

### 1.2 Adaptive Depth, Alignment & Burst Closure (`[Measured]`)
Addressing the remaining adaptive-speculation, prefill-alignment, and observability traps closed the final gap under heavy concurrent multi-turn bursts on the 4-card long-context profile (`TP4×EP4`, `1M`, `slice=4096, share=50%`, `T=1.0`, `tools`):
- **`SmartDynK` `K=3` truncation eliminated**: Removing the hardcoded `PromptLookup=3.6` cap, recalibrating 5-anchor `{4K, 16K, 120K, 256K, 512K}` silicon priors (`+` linear continuation to `1M`), switching `t_ema_` to length-invariant normalized ratio `r_ema_` across 6 context buckets, and isolating `<think>` from post-`</think>` constrained JSON/`tool_calls` cut unwanted `K=3` truncation from **`15.8% / 7.4% / 15.6% → 0.0%`** across 50K, 220K, and 8-stream PL-heavy agent bursts (`B=8 40K`: **`502.1 → 545.4 tok/s [+8.6%]`**, `tok/slot-step 4.415 → 4.977 [+12.7%]`, `acc_hist[2]` cliff `-64.1%`; overall `auto_new = 308.4 tok/s` beating both `auto_old = 301.7` and `fixed6 = 306.6–307.6`) while keeping genuine low-acceptance `<think>` fallback active (`7.6%` on high-entropy reasoning).
- **4.2× non-256-aligned cache-hit prefill cliff fixed**: Introducing single-source-of-truth `sp4_align_base(off)` in both `build_save_points()` and `slice_limit` restored full 4-card SP4 prefill on non-256-aligned cache hits (`cached % 256 != 0`) across both `stage=0 (<64K)` and `stage=1 (>=64K)`:
  - **24-stream isomorphic burst replay (before vs. after alignment fix, 240s timeout)**:
    - `stage=0 (<64K)` unaligned prefill: **`4,642 → 15,141 tok/s (+3.26×)`** (min `12,715 tok/s`);
    - `stage=1 (>=64K)` unaligned prefill: **`5,200 → 16,180 tok/s (+3.11×)`** (min `15,150 tok/s`);
    - Timeout aborts: **`6 / 24 → 0 / 24 (-100%)`**; burst wall time **`241.2 s (incomplete) → 149.4 s (24/24 complete)`**; `TTFT p95 230.7 s → 134.6 s (-41.7%)`;
    - Decode throughput: `p50 51.9 → 59.8 tok/s (+15.2%)`, `max 82.9 → 156.7 tok/s (+89.0%)`, `avg_tok_per_step 4.086 → 4.581 (+12.1%)`;
    - Dashboard false `"0 running · N waiting"` polls: **`301 / 481 (62.6%) → 0 / 298 (0.0%)`** via `/health` `prefilling_requests` + `active_prefill_tokens_{done,total}`.
- **Decode-interval concurrency & benchmark purity**: `[req #...]` and `usage.prompt_cache_timing` now emit `avg_act_dec` (mean active decode slots across the request's decode interval) and `pf_stolen_ms` (wall ms preempted by concurrent prefill slices), and `--server-role prod|bench|staging` + `server_instance_id` + `uptime_sec` decouple benchmark runs from production telemetry.

---

## 2. Eight Structural Traps Behind Lab-vs-Production Gaps

1. **Lab Profile ≠ Production Profile**: Validating only `C1 T=0` or uniform synthetic prompts hides slow paths triggered exclusively by `T > 0 + tools + <think> + mixed <64K/256K + 20% aborts`.
2. **Silent Fallback Is Worse Than Crashing**: A crash fails CI immediately; silent fallbacks keep `/health = ok` while running at 20% speed (e.g., `temperature=1.0` bypassing greedy-only Guided fast-accept; locked `mlock` host tables still falling through to `::pread()` when `cache_gb == 0`; `delta=131` missing a `batch_pf_max_len=128` cliff by 3 tokens).
3. **Single-Slot Serialization + Hard Threshold Cliffs**: A single serial `active_prefill` slot combined with long-prefix bias and long defer bounds (`15 s`) creates 20× TTFT starvation cliffs for short `<64K` requests, while `code_pool` near 95% risks sudden fallback-tier degradation (e.g., wide `B1_c1_wide K=8` compilation adding `+5.2 MiB` on top of `B=16` pushes `code_pool` past `92%`).
4. **Adaptive Control Laws Decoupled from Live Distributions**:
   - Hardcoding `PromptLookup` expected acceptance at `3.6` (when real PL hits average `4.23+` tokens/hit) alongside stale pre-optimization `T(6)/T(3)` priors forces `SmartDynK` to truncate `K=6 → K=3`;
   - Freezing latency priors at `120K` and storing raw-ms EMAs inside a single `>48K` bucket contaminates `200K–512K` decisions across sequence lengths;
   - Sharing one per-slot acceptance EWMA across `<think>` (high entropy, 60% of tokens) and post-`</think>` constrained JSON/`tool_calls` drags down structured output speculation right after `</think>`.
5. **Observability Blind Spots & Snapshot Distortion**:
   - Omitting `queue_wait_ms` and `post_restore_gap_ms` hides tens of seconds of queueing inside TTFT;
   - Logging end-of-request `active=` snapshots instead of decode-interval `avg_act_dec` and `pf_stolen_ms` misattributes prefill preemption and multi-stream contention;
   - Exporting only `active_requests` (decode slots) without `prefilling_requests` causes dashboards to report `"0 running · 32 waiting"` throughout long prefill bursts (`62.6%` of burst polls before the fix);
   - Mixing benchmark/cold-restart traffic into production telemetry databases without checking `server_role` distorts daily cache-hit dashboards.
6. **Cross-Layer State Split-Brain**: Parent/launcher processes locking memory (`mlock`) or configuring cache budgets without explicitly propagating effective state to worker processes causes silent divergence between assumed and actual runtime behavior.
7. **Conflating Software Regressions with Physical Hardware Faults**: Treating physical interconnect (RoCE NIC) uncorrectable counter increments identically to software errors either masks real hardware maintenance needs as "noisy alerts" or falsely blocks software changes for physical link faults.
8. **Alignment-Boundary Multiplication Cliffs (Non-256-Aligned Cache-Hit Prefill)**: When a scheduler slices prefill at an exact hardware macro multiple (`slice_limit = off + 4096`) while prefix-cache restores land on arbitrary even offsets (`cached % 256 != 0` on ~69% of multi-turn cache hits), leaving zero headroom for the engine's `pf128_(21L)` alignment header causes **every** slice to fall short of the 4-card SP4 macro (`4096`), trapping all 35+ subsequent slices in single-card `pf256` at **`3.6–3.9K tok/s` (`-4.2×`)** instead of **`15–16K tok/s`**. A single-source-of-truth alignment helper (`sp4_align_base(off)`) shared between `build_save_points` and `slice_limit` resolves both alignment headroom and checkpoint splitting permanently.

---

## 3. Ten Engineering Laws for Serving Engine Development

1. **Production Profile Is the Baseline**: Every release gate must replay the real multi-stream distribution (`>=95% tools`, `T in [0.8, 1.0]`, mixed short/long shared-prefix prompts, **non-256-aligned cache hits**, `4–8` concurrency, `~20%` aborts).
2. **Default Paths Must Be Fast Paths**: Out-of-the-box defaults (`default_temperature=1.0`, `--engram-residency auto`, `--engram-cache-gb 0`, `--profile interactive`, `--smart-dyn-k auto`) must hit the primary fast paths without requiring hidden tuning flags.
3. **Zero Silent Fallbacks**: Every fast path (Guided fast-accept, host-table `resident_mmap`, TP4 sparse top-k AllGather, `shared_idx` batching, SRPT bypass, SP4 aligned macro prefill) must expose dedicated hit/fallback counters or speed gates wired to explicit `slowpath_alerts`.
4. **Fast-Path Hit-Rate & Alignment Assertions Beat Raw Speed Scores**: Raw `tok/s` fluctuates with prompts and concurrency, whereas structural invariants (Guided `>90%`, `mlock` `io_reads == 0`, `shared_idx_batched_pages > 0`, non-256-aligned cache-hit tail prefill `>= 10,000 tok/s`) are deterministic contracts enforced with non-zero exit codes.
5. **Smooth Fairness & Macro Alignment Over Hard Cliffs**: Replace single-slot head-of-line blocking and brittle cutoffs with starvation-free SRPT, aging bounds, short-tail bypass, pressure-gated cache reclamation, and alignment-aware slice boundaries (`sp4_align_base`).
6. **Bounded Length-Invariant & Phase-Aware Online Calibration**: Adaptive control laws must anchor across the full operating sequence span (`4K–512K+`), calibrate dimensionless ratios (`step_ms / prior_ms`) rather than raw ms across mixed lengths, measure Prompt-Lookup acceptance online instead of hardcoding ceilings, and separate distinct generation regimes (`<think>` vs. constrained structured JSON/`tool_calls`).
7. **Zero-Blind-Spot End-to-End Timing, Interval Concurrency & Prefill Visibility**: Decompose TTFT exhaustively (`queue_wait_ms + restore_ms + stage_upload_ms + post_restore_gap_ms + tail_prefill_ms ~= ttft_ms`, error `<= 5 ms`), track decode-interval `avg_act_dec` and `pf_stolen_ms`, and export `prefilling_requests` + `active_prefill_tokens_{done,total}` in `/health` and `/metrics`.
8. **Single Source of Truth Propagated Across Processes**: Explicitly pass parent-verified residency/budget state into worker processes, share alignment math (`sp4_align_base`) between checkpoint planners and slice schedulers, and log truthful effective values at `READY` and `/health`.
9. **Strict Separation of Production and Benchmark Telemetry**: Default all benchmark/eval scripts to isolated non-production ports (`:18081+`), tag non-production instances with `--server-role bench|staging`, and expose `server_role`, `server_instance_id`, and `uptime_sec` in `/health` so production monitors filter out cold tests cleanly.
10. **Separate Software Failures from Hardware Alerts**: Pre-release gates and health checks must cleanly distinguish software slow-path regressions (`[SW-FAIL]`, exit code `1`) from physical link/NIC error increments (`[HW-WARN]`, exit code `2`), never silently ignoring either.

---

## 4. Pre-Release 7-Point Fast-Path Checklist

Verify every item before tagging a release or promoting a production server binary:

1. **Binary & Config Truthfulness**: Confirm `READY` log and `/health` match the exact intended `prefill_share_pct`, `prefix_cache_mb`, `chunk_active_slice_toks`, `default_temperature`, and `server_role`, with the previous launcher script preserved untouched for instant rollback.
2. **Production Profile Replay**: Run `python3 tools/eval_prod_agent_gate.py --url <isolated_endpoint>` (multi-stream `>=95% tools`, `T in [0.8, 1.0]`, mixed `<64K`/`64K–256K` shared-prefix prompts, non-256-aligned cache-hit prefill probe, `~20%` aborts) — never rely solely on single-stream `T=0` smoke tests.
3. **Fast-Path Hit & Alignment Assertions**: Confirm Guided fast-accept **`>90%`** with `100%` valid tool-call JSON, locked host-table **`io_engine="mmap"` & `io_reads == 0`**, concurrent shared-prefix **`shared_idx_batched_pages > 0`**, non-256-aligned cache-hit tail prefill **`>= 10,000 tok/s`**, and **`slowpath_alerts`** free of software alerts.
4. **Queueing, TTFT Closure & Interval Telemetry**: Confirm `<64K` `queue_wait_ms` p95 **`<= 5,000 ms`** under concurrent cold prefills, `max |ttft_ms - sum(5 parts)| <= 5.0 ms`, `avg_act_dec` & `pf_stolen_ms` populated in `[req #...]` and `usage.prompt_cache_timing`, and `/health` `prefilling_requests == 1` advancing monotonically during long prefill.
5. **Adaptive Speculation Health**: Verify `SmartDynK auto` matches or beats `fixed6` on multi-stream PL/long-context coding-agent workloads with **`0%` spurious `K=3` truncation** on PL hits while retaining genuine low-acceptance fallback on high-entropy `<think>`.
6. **Resource Conservation & Zero Leaks**: Confirm byte-exact HBM conservation (`+0 B` on reference 4-card long-context & 8-card EP8 profiles), `code_pool < 92%` (`< 75 MiB` on 4c 1M) with `evictions == 0` and `fb128_degraded_f2 == false`, zero post-drain `/dev/shm` leases/pins after aborts, and clean `SIGTERM` shutdown.
7. **Telemetry Purity & SW/HW Separation**: Keep benchmark/cold-test scripts pinned to isolated ports (`:18081+`) with `--server-role bench`, and inspect physical interconnect counters (`roce_uncorrectable_delta`) separately under `[HW-WARN]` (`exit 2`) without conflating them with software regressions (`exit 1`).
