# GaudiRun v2.1.1 Release Notes

**License**: Apache-2.0  
**Upgrade Path**: `v2.1.0` -> `v2.1.1`  
**Target Platform**: 1x–8x Intel Gaudi2 (HL-225), SynapseAI 1.24.1, Ubuntu 22.04/24.04  
**Issue Reference**: `Refs #10` (interim hotfix — **Issue #10 remains open** pending the full long-term root fix described in [Section 4](#4-known-boundaries-and-long-term-root-fix-roadmap))

---

## 1. Release Overview

GaudiRun **v2.1.1** is a focused, drop-in interim hotfix on top of [`v2.1.0`](RELEASE_NOTES_v2.1.md) addressing the high-concurrency stochastic (`temperature > 0`) throughput drop reported in **GitHub Issue #10** (`Refs #10`).

With **`+0 B` HBM overhead**, **`0` new `G2M_*` environment variables**, and **zero accuracy compromise**, `v2.1.1` lifts 4-card 1M DeepSeek-V4.1-Flash `C16 (1×520K + 15×4K)` stochastic (`T=1.0`) decode throughput from **`~51%`** of greedy (`T=0.0`) to **`~93.7%`** (`93.70%` server decode / `93.72%` client E2E), lifts `16×4K` to **`94.96%`**, eliminates cross-temperature `SmartDynK` lock-in when switching from `T=1.0` back to `T=0.0`, and fixes a latent empty-proposal-table edge case in lossless Leviathan speculative verification.

> **Transparency Note (`Refs #10`)**: This release is a **targeted interim mitigation**, not the final closure of Issue #10. Issue #10 stays open while we complete the full long-term root fix: widening single-pass batched stochastic drafting beyond `B_plan = 16` (`16 -> 64/128`), computing exact on-chip global normalizer `Z` / `logit[x_draft]` to eliminate remaining sparse-verification fallbacks, and migrating `T > 0` target sampling and lossless Leviathan Eq.11 verification fully onto the HPU.

---

## 2. What Changed in v2.1.1

### HPU-Parallel Batched Stochastic Markov Drafting (`B <= 16`, `+0 B` HBM)
- Extended the Gaudi2 pure-VPU Top-192 sampler kernel (`tpc/kernels/dsv41_markov_sample_top192_gaudi2.c`) from single-stream `grid = 1` to parallel multi-stream execution (`grid = B`, `1 <= B <= 16`) with per-slot `(temperature, top_k, top_p, seed, greedy_flag)` support and a dedicated TP4 per-rank Top-48 16-lane packer mode (`mode = 2`), keeping `0` VLM spills, `0` LUTs, `0` scalar global stores, and `0-ULP` bit-exact legacy `B = 1` parity.
- Reused existing scratch slices (`sc_.dfly_cand_ids` and `sc_.tp4_ag_part/recv`) with fail-closed geometry/alignment validation for strict **`+0 B` HBM** overhead, and built stochastic draft plans lazily on demand so pure greedy (`T = 0`) traffic incurs **`+0 B`** `code_pool` overhead and zero extra PCIe transfers.
- Wired cross-rank-deterministic per-slot stochastic drafting parameters and strict-aliasing-safe `batch_q_dists` readback across all three linear verification call sites (primary sparse, upfront dense, and TP4 lazy fallback), defensively masking Prompt Lookup (`has_pre_draft`) slots to Dirac verification (`nullptr`).

### Control-Plane Isolation, Minimal-Span TP4 Fallback Gather & Parallel CPU Verification
- **Dual-regime `SmartDynK` isolation**: Split step-timing calibration tables into independent `T = 0` (greedy) and `T > 0` (stochastic) regimes and reset sticky dwell/probe state on regime transitions (`T = 0 <-> T > 0`), restoring `K = 6` on the very first step when switching back from `T = 1.0` to `T = 0.0`.
- **Straggler-weighted mixed-context cost model**: Replaced pure `max_ctx` batch latency estimation with per-slot evaluation blended at `85% mean + 15% max` (exact mathematical identity on uniform-context batches), preventing mixed long+short batches (`1×520K + 15×4K`) from being mispriced as `16×520K` and prematurely downgraded to `K = 3`.
- **Minimal-span symmetric TP4 logit gather**: Replaced full-batch `gather_tp4_logits(0, T_ver)` on sparse misses with a 256-row bitmask and contiguous span coalescing planner (`plan_tp4_gather_spans`) executed symmetrically across all world ranks (deadlock-safe on both 4-card TP4 and 8-card DP2×TP4), cutting fallback gather row volume by **`~92.6%`**.
- **Persistent fork-safe parallel CPU verification**: Batched PDMA D2H downloads on the main thread (preserving single-threaded runtime safety) and dispatched disjoint per-slot CPU verification onto a persistent worker pool (`StochasticVerifyPool`), delivering bit-exact parity (tokens, `float32` logprobs, and Guided JSON FSM state) with serial verification.
- **Zero-silent-fallback observability**: Added `smart_dyn_k_regime`, `sparse_verify_{attempts,hits,fallbacks}_total`, `sparse_verify_hit_rate`, `tp4_gather_{calls,rows_actual,rows_full_batch}_total`, and `tp4_gather_rows_saved_ratio` to `/health` and matching `g2m_*` counters/gauges to Prometheus `/metrics`, plus rate-limited `[g2m][sparse-verify]` fallback diagnostics.

### Lossless Speculative Verification Edge-Case Fix
- Hardened `leviathan_verify_step` and `leviathan_verify_tree2_root` in `include/g2m/spec_sampling.hpp` so a non-null but empty `DraftSparseDist` degrades cleanly to Dirac verification (`q_dist = nullptr`) instead of computing `q(dk) = 0 -> accept_p = 1.0`.

---

## 3. Verified Real-Silicon Performance & Integrity (4×HL-225, `1M TP4×EP4`)

Measured directly on `v2.1.1` on **4× Intel Gaudi2 HL-225** (`TP4×EP4`, `1M` context, `--chunk-active-slice-toks 4096`, `+0 B` HBM, `0` new `G2M_*` environment variables):

| Scenario (`DeepSeek-V4.1-Flash`, `4×HL-225 1M`) | `T = 0.0` (Greedy) | `T = 1.0` (Stochastic) | `T=1.0 / T=0.0` | Key Telemetry |
| :--- | ---: | ---: | ---: | :--- |
| **`C16: 1×520K + 15×4K`** (Issue #10 headline) | `511.74 tok/s` | **`479.49 tok/s`** | **`93.70%`** (E2E `93.72%`) | `T=0` `k6=78, k3=0`; `T=1` `k6=39, k4=9, k3=53, k1=0` (`cur=6`); sparse hit `97.99%` |
| **`C16: 16×4K`** (high-concurrency short) | `741.43 tok/s` | **`704.07 tok/s`** | **`94.96%`** | `avg_tok/step = 3.313` (`k6=71 > k3=9`); sparse hit `97.33%` |
| **`C1: 1×4K`** (single-stream interactive) | `167.65 tok/s` | **`145.86 tok/s`** | **`87.00%`** (E2E `87.07%`) | Step latency `19.94 vs 19.58 ms`; legacy `B=1` `0-ULP` bit-exact (`-1.80%` TPC cycles) |
| **`T=1.0 -> T=0.0` immediate switch** (no restart) | — | **`770.98 tok/s`** (`T=0.0`) | **`103.99%`** vs cold `T=0.0` | Regime resets `stoch -> greedy` immediately (`k6=67 > k3=10`, `k1=0`) |
| **Mixed `8×T=0 + 8×T=1` concurrent batch** | — | **`667.02 tok/s`** | — | `K=6` dominant (`k6=73 > k3=21`, `k1=0`); `0` errors |
| **Cumulative sparse verify & TP4 fallback gather** | — | — | — | **`97.47%`** sparse hit (`3,274/3,359`); **`92.56%`** TP4 rows saved (`451/6,060`) |

- **Precision & Hardware Hygiene**:
  - Gold Oracle `eval_ppl_logprob --check-coverage`: **`6/6 PASS + COVERED`** (`PPL = 1.657466` vs BF16 Oracle `1.663207` and MXFP8 Oracle `1.656700`, `0` uncovered fast paths).
  - Non-repeating `128K` Needle: **`8/8 PASS`** (up to `25,416.5 tok/s` at `120K`).
  - Memory & runtime health: `+0 B` HBM (`synapse_free_bytes = 1,851,505,664 B`), peak `code_pool` `67.55–73.24 MiB` (`< 85 MiB`, `0` evictions), `0` SRAM evictions, `0` software slow-path alerts (`alerts=[]`), `0` `4K` large PCIe fallbacks, `0` kernel hardware log errors.

---

## 4. Known Boundaries and Long-Term Root Fix Roadmap

Because `v2.1.1` is an interim hotfix, **GitHub Issue #10 remains open** for the following planned follow-ups:

1. **Widen single-pass batched stochastic drafting (`B_plan`: `16 -> 64/128`)**: Under `+0 B` scratch reuse, single-pass parallel stochastic drafting currently covers `B_plan <= 16`; larger batches (`B = 32/64`) execute cleanly via `B_plan = 16` micro-batch chunking. Expanding `B_plan` to `64/128` will remove chunking overhead at ultra-high concurrency.
2. **Eliminate sparse-verification fallbacks & migrate `T > 0` verification fully to HPU**: Currently `~2.5%` of high-entropy stochastic verify slots still fall back to minimal-span TP4 logit gathers and CPU verification. Follow-up work will compute the exact global partition normalizer `Z` and `logit[x_draft]` on-chip to eliminate tail fallbacks, and ultimately move full `T > 0` target sampling and lossless Leviathan Eq.11 residual verification onto the HPU to remove host CPU verification and D2H logit traffic completely.
3. **8-card `DP2×TP4` silicon telemetry follow-up**: All TP4 minimal-span gather symmetry and asymmetric-DP barrier invariants are verified in pure-CPU L0 and TSan tests; dedicated 8-card `DP2×TP4` `C32+` `T=1.0` benchmark validation will accompany the `B_plan` expansion.

---

## 5. Upgrade & Verification Summary

### Upgrading from `v2.1.0`
- **No CLI, config, or weight changes required** (`v2.1.1` is a drop-in replacement for `v2.1.0` using the same `.g2w` weight packs and MME descriptors).
- **Source builds**: pull `v2.1.1` and rebuild (`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`).
- **Docker Compose**: rebuild the local engine image (`docker compose build gaudirun`) and restart (`docker compose up -d`).
- **Prebuilt tarball**: extract `gaudirun-v2.1.1-synapse1.24.1-ubuntu24.04-x86_64.tar.gz` after verifying `.sha256`.

### Test & Guard Coverage
- **New Pure-CPU L0 & Sanitizer Suite (`test_issue10_t1_verify_and_dynk`, `cpu_l0`)**: `124` assertions + `8/8` `--prove-red` fault-injection checks covering `SmartDynK` dual-regime isolation, mixed `1×520K + 15×4K` cost modeling, TP4 minimal-span gather & 8-card asymmetric barrier symmetry, `B = 1..16` parallel vs serial bit-exact verification (with real `GuidedDecoder`), RPC `has_pre_draft` masking, 4-rank TP4 seed lockstep, unpacked `q_dist` acceptance leap, and empty `DraftSparseDist` Dirac safety.
- **Gen4 TPC Hardware Simulator Suite (`tools/tpc_sim_issue10_markov_batch_check.cpp`)**: `6/6` `--prove-red` checks, `B = 1` `0-ULP` bit-exact A/B, DP `B = 2..16` & TP4 two-stage FP64 oracle parity, and 20,000-trial Leviathan Eq.11 statistical unbiasedness (`TVD < 0.015`, chi-square gate).
- **Repository, Sanitizer & Gateway Gates**: Release `ctest -L cpu_l0` `42/42 PASS`, `ASan+UBSan+LSan` `42/42 PASS`, `TSan` `41/41 PASS`, `tpc_sim_check` `39/39 PASS`, `258/258` direct TPC kernels (`0` VLM spills, SRAM `code_pool` `80,128 B` headroom), `0` OSS hygiene issues, `0` new `G2M_*` env vars, `0` TPC ABI mismatches, `0` C++20/control-plane guard violations, and Rust `gateway/` `86/86` Cargo tests + `0` Clippy warnings + `0/250` Rust↔C++ differential fuzz mismatches.
