# Contributing to g2m (GaudiRun)

Thank you for your interest in contributing to `g2m`, a pure C++20 Direct-SCAL inference engine for Intel Gaudi2 (HL-225).

## Engineering Conservation Laws

All pull requests MUST uphold the repository's six core conservation laws:

1. **Zero Accuracy Compromise**: Every kernel, scheduler, and speculative decoding change must preserve 6-digit exact PPL/logprob parity (`tools/eval_ppl_logprob.py`), BF16 Golden Oracle exactness (`tools/dsv41_golden_oracle.py`), and `C1 == C4` batch invariance (`tools/eval_batch_invariance.py --require-c1-parity`).
2. **Zero Net New `G2M_*` Environment Variables**: New runtime/server knobs MUST be exposed as CLI flags on `g2m_server` / `g2m_dsv41_test`, never as new `G2M_*` environment variables. Enforced statically by `tools/check_static_guards.py`.
3. **Byte-Exact HBM & `code_pool` Conservation**: On the reference 4-card `1M C64 AUTO` profile, `synapse_free_bytes` must remain unchanged (`+0 B`) and SCAL `code_pool` residency must stay strictly within budget with `ev=0`.
4. **Zero TPC VLM Spill Regressions & Zero ABI Mismatches**: Every direct TPC kernel must pass `tools/check_direct_kernels.sh build/tpc` (no `LOOKUP*`/`CALC_FP_SPECIAL`, zero VLM spill regressions) and `tools/check_tpc_abi.py` (0 tensor/scalar count mismatches).
5. **Strict Library Layering**: Keep `g2m_runtime` and `g2m_serving` (and `g2m_text`) 100% model-agnostic. `test_runtime_serving_isolation` must link with zero `dsv41_*` or `engram` symbols.
6. **Strict Clean-Room Licensing**: Contributions must be original Apache-2.0 work (or compatible MIT/BSD/Apache-2.0 dependencies properly attributed in `NOTICE`). Never submit code copied or adapted from AGPL/GPL repositories.

## Local Build & Mandatory L0 Checks

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# L0 Static Guards, ABI, Kernel Spill, and OSS Hygiene
python3 tools/check_static_guards.py
python3 tools/check_tpc_abi.py
bash tools/check_direct_kernels.sh build/tpc
python3 tools/check_oss_hygiene.py

# L0 Unit & Architectural Isolation Tests
./build/test_runtime_serving_isolation
./build/test_sram_layout
./build/test_sync_manager
./build/test_safety_guards
./build/test_prefix_nvme_l2
./build/test_guided_decoding
./build/test_srpt_scheduler
./build/test_slowpath_alerts
python3 tools/test_mtp_varlen.py
python3 tools/eval_prod_agent_gate.py --self-test
```

## Production Agent Profile Pre-Release Hard Gate

> See [docs/PROD_FASTPATH_GUIDELINES.md](docs/PROD_FASTPATH_GUIDELINES.md) for the full design rationale, eight production slow-path traps, ten fast-path engineering laws, and the 7-point pre-release checklist.

Synthetic single-stream greedy (`T=0`) tests can miss deployment slow paths that only appear under realistic multi-stream coding-agent workloads. Before cutting a release, run the permanent production-profile gate against a live `g2m_server` instance:

```bash
python3 tools/eval_prod_agent_gate.py --url http://127.0.0.1:18081 --out /tmp/prod_agent_gate.json
```

This gate replays a multi-stream (`4-8` concurrent streams) production coding-agent profile (`>=95%` requests with `tools` + `enable_thinking=true`, stochastic sampling `T in [0.8, 1.0]`, `top_p=1.0`, mixed short `<64K` and long `64K-256K` prompts including shared-prefix concurrent bursts, plus `~20%` mid-flight client aborts) and exits non-zero on ANY violation of the release redlines:

1. **Guided Fast-Accept & Schema Validity**: `guided_fast_accepts_delta / guided_steps_delta > 0.90` and `100%` valid JSON `tool_calls` arguments on completed tool-calling responses.
2. **Host-Table Zero-Syscall Residency**: When `/health` reports locked residency (`mlock` / `mlock-strict` / `keeper`) with `resident_ratio >= 0.99`, `io_engine != "pread"`, both shards report resident, and `io_reads_delta == 0`.
3. **Short-Request Anti-Starvation**: Under concurrent short + long load, `<64K` requests keep `queue_wait_ms` p95 `<= 5000 ms`.
4. **Shared-Page Indexer Batching**: Concurrent shared-prefix requests activate `shared_idx_batched_pages_delta > 0`.
5. **SCAL `code_pool` Safety**: `code_pool_used_bytes / code_pool_cap_bytes < 0.92`, `code_pool_evictions == 0`, and `code_pool_fb128_degraded_f2 == false`.
6. **Zero-Blind-Spot TTFT Accounting**: Every completed request emits `queue_wait_ms`, `restore_ms`, `stage_upload_ms`, `tail_prefill_ms`, and `post_restore_gap_ms` in both `[req #...]` logs and `usage.prompt_cache_timing` with `abs(ttft_ms - sum(parts)) <= 5 ms`.
7. **Post-Drain Zero Leaks & Zero Software Slow-Path Alerts**: After all streams and mid-flight aborts finish, zero unattached `/dev/shm` leases/pins leak and no software `slowpath_alerts` are active.
8. **Non-256-Aligned Prefix-Hit Prefill Fast Path**: Warming a non-256-aligned prefix (`cached % 256 != 0`) and sending a `48K-96K` tail alongside an active decode stream (`active_slice = 4096`) must sustain tail prefill speed `>= 10,000 tok/s` (preventing fallback to single-card `pf256`).
9. **RoCE Hardware Integrity**: `roce_uncorrectable_delta == 0` (physical NIC increments are explicitly classified as `[HW-WARN]` with a distinct non-zero exit code `2` vs `[SW-FAIL]` exit code `1`, never silently ignored).

## README Authoring Standards

All updates to `README.md` and `README.zh-CN.md` (including new model backends and major releases) MUST follow these seven principles:

1. **Multi-Model Positioning First**: Headline, badges, opening summary, and overview explicitly reflect the multi-model engine; every supported model follows the same narrative template.
2. **Lead with Core Differentiators**: Foreground the engine's headline strengths (cold prefill throughput, multi-tier prefix cache reuse, multi-card scaling, and HBM efficiency) above the fold.
3. **Charts-First, Table-Light**: Keep the reading flow `Hero & compact overview → Benchmark SVGs → Quick Start → Architecture ideas → Changelog`. Prefer dual-theme (`-light.svg` / `-dark.svg`) charts highlighting the **best operating points per card count** over dense benchmark tables; keep raw full matrices in `docs/` empirical reports.
4. **Card-Count-Indexed Launch Guides**: Every model in Quick Start states minimal prep plus optimal flags grouped by card count (`1c / 2c / 4c / 8c`) and ready-to-run Docker Compose commands with zero obsolete flags or mounts.
5. **Idea-Driven & Symbol-Clean Prose**: Keep secondary sections (advanced features, architecture, release notes) concise and scannable as short high-level ideas and bullets. Omit internal C++ function, struct, or macro identifiers from READMEs; link to `docs/` for deep dives and full CLI references.
6. **Impact-Ranked Changelog, Hotfixes Last**: Place release notes near the end (never displacing benchmark charts), ordered by user and architectural impact, followed by a compact trailing `Notable Hotfixes` subsection.
7. **Empirical Integrity & Bilingual Parity**: Report only real-silicon measurements with explicit workload/suite qualifiers, never claim unpublished artifacts (e.g., unpushed container registries), and keep `README.md` and `README.zh-CN.md` 100% aligned in structure, charts, flags, and numbers.

## Pull Request Checklist

- [ ] Compiles cleanly under GCC 13+ with `-Wall -Wextra` (zero new warnings).
- [ ] All L0 tests and static/ABI/spill/hygiene gates pass (`0` failures), including `python3 tools/eval_prod_agent_gate.py --self-test`.
- [ ] Silicon verification run on Gaudi2 hardware for any runtime, kernel, or scheduler change (with exact command, workload, `eval_prod_agent_gate.py` scorecard, and `G2M_PREFIX_CACHE_MB=0` conditions reported).
- [ ] No hardcoded personal paths, private LAN IPs, or secrets introduced.
- [ ] Documentation (`docs/architecture.md`, `README.md`, `README.zh-CN.md`) updated following `README Authoring Standards` if public flags, models, or architecture changed.
