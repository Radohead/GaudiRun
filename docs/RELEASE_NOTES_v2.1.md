# GaudiRun v2.1.0 Release Notes

**License**: Apache-2.0  
**Upgrade Path**: `v2.0.0` -> `v2.1.0`  
**Target Platform**: 1x–8x Intel Gaudi2 (HL-225), SynapseAI 1.24.1, Ubuntu 22.04/24.04

---

## 1. Release Overview

GaudiRun **v2.1.0** builds on `v2.0.0` with production-hardened 1M-context serving, native ScaleUpArc RDMA collective transport, dynamic multi-stream scheduling improvements, native zero-HBM on-HPU streaming vision and LGPL video decoding for DeepSeek-V4.1-Flash, an optional standalone Rust/Axum asynchronous L7 sidecar gateway, C++20 safety hardening, and a slim PyTorch-free Docker runtime.

> **Production Soak Proof**: Continuously validated for **`12h30m+`** on 4x Intel Gaudi2 HL-225 (`TP4xEP4`, `1M` context) serving real multi-stream coding-agent traffic — **`2,230` requests**, **`5.60M` generated tokens**, **`0` crashes**, **`0` SCAL `code_pool` evictions**, **`0` idle KV frame audit violations**, and **`100%` native collective fast-path execution** (`0` VA out-of-bounds fallbacks, `0` host credit stalls).

---

## 2. Major Highlights

### ScaleUpArc Native RDMA Collectives
- Direct bare-metal RoCEv2/ARC collective transport (`--comm-backend auto` -> `native`) is now enabled by default on both 4-card and 8-card **DeepSeek-V4.1-Flash** and TP4 **Mistral 5** deployments (explicit `--comm-backend hcl` fallback preserved).
- On 4-card 1M DeepSeek-V4.1-Flash, native RDMA frees **`+125` to `+127` KV frames** (reaching the `3,855 / 3,855` 32-bit AGU ceiling) plus **`+197.5 MiB` spare HBM per card** (**`+265 MiB/card`** combined), while sustaining `100%` TPC collective fast paths (`0` EDMA fallbacks).
- Achieves **`160/164` (`97.56%`)** on HumanEval 164 (`T=0.0`) with **`0` `SyntaxError`** and **`0` `IndentationError`**.

### Dynamic Multi-Stream Scheduling & 1M Paged KV Hardening
- Refactored the continuous-batching scheduler into 12 modular Layer-2 translation units (`<=800` LOC per file) backed by pure-function control-plane laws (starvation-free SRPT prefill, short-tail HoL bypass, and leak-free OOM preemption).
- Cut multi-stream short-request queue latency (`queue_wait_ms` p95) by **`5.0x–5.1x`** (`7.72 s` -> `1.52–1.55 s`) and fixed the non-256-aligned cache-hit prefill cliff, delivering **`3.1x–3.3x`** faster unaligned tail prefill (**`16.5K tok/s`** under active decode with `--chunk-active-slice-toks 4096`).
- Improved 4-card DeepSeek-V4.1-Flash decode step latency by **`-16.9%`** at 4K (`20.21 ms` -> `16.79 ms` 50 MHz HW span) and **`-16.1%`** at 120K (`24.63 ms` -> `20.66 ms` verify), while raising 120K Needle cold prefill to **`25.9K–27.7K tok/s`** (`+57.8%`, `8/8` PASS).
- Added continuous idle KV-frame leak auditing (`0` violations) and automatic 2 MiB Transparent Hugepage (`0x1ffe1`) Host PMMU mapping recovery with `/health` `host_pcie_maps` collapse telemetry (`0` 4 KiB fallback stalls).
- Replaced fixed `8,192`-checkpoint `/dev/shm` over-allocation with a deterministic proportional `PrefixShmPool` budget law (`1/12` checkpoint share + SIGBUS-safe `/dev/shm` `avail/3` cap), eliminating up to **`29.66 GiB`** of unnecessary host `/dev/shm` RAM footprint.
- Promoted FP32 MoE collectives (`--comm-rs-fp32 1`) as the safe default on all 8-card `ep_size >= 8` topologies (keeping explicit `--comm-rs-fp32 0` escape hatch and leaving `<=4`-card defaults unchanged), and added adaptive pre-unpacked FP8 KV scratch sizing (`64 MiB` for `<=256K`, `256 MiB` for `>256K`, `+0 B` on 4-card 1M multi-slot serving).

### Native On-HPU Streaming Vision & LGPL In-Memory Video (DeepSeek-V4.1-Flash)
- Added zero-permanent-HBM streaming HPU vision execution (`--vision-hpu-mode stream`, `cos >= 0.9989` vs reference) alongside the existing zero-HBM host-CPU sidecar.
- Hardened consecutive-image streaming HPU vision execution against shared-runtime credit deadlocks by draining prior fence-63 work (`drain_fence63_sync()`), using `pdma_h2d_devva_scatter_sync`, and overlapping layer plans via credit-ownership-safe `run_chain()` so caller-owned LLM host credits remain intact across interleaved requests.
- Added two-stage on-demand `/dev/shm` materialization & `VisionMetaCache` (`--vision-meta-cache-mb`, default `16 MiB`, closes #9) and dynamic `dlopen` LGPL FFmpeg video decoding (`--video-decoder libav`) with strict license enforcement (GPL builds are rejected fail-closed).

### Optional Standalone Rust/Axum Async Sidecar Gateway & Unified `/v1/radix_digest` v2
- Integrated an optional, zero-coupling Rust/Axum L7 sidecar in [`gateway/`](../gateway/README.md) (`#![forbid(unsafe_code)]`, zero CMake/C++ FFI dependencies, strictly permissive Cargo dependencies).
- Provides progress-aware streaming timeouts (`ttft_timeout_ms = 300s`, `stream_idle_timeout_ms = 120s` reset only on substantive SSE `data:` chunks), 3-level DRR backpressure queuing, constant-time Bearer/`x-api-key` auth, Fail-Closed `X-G2M-Tenant` isolation, global prefix-aware routing with `KV >= 90%` overflow protection, and lossless Anthropic Messages (`/v1/messages`) & OpenAI Responses (`/v1/responses`) protocol translation.
- Shipped unified `GET /v1/radix_digest` v2 (`utf8_canon_sha256_b256_v2`, integer-only zero-float canonicalization, SHA-256 Bloom filter, fail-closed `keyspace_mismatch` detection, single shared cross-language fixture [`tests/fixtures/radix_canon_v2_vectors.json`](../tests/fixtures/radix_canon_v2_vectors.json)); see [`gateway/docs/radix_digest_contract.md`](../gateway/docs/radix_digest_contract.md).
- Opt-in via `docker compose --profile gateway up -d`; default `docker compose up -d` (pure engine) is 100% unchanged.

### C++20 Safety Hardening & Slim PyTorch-Free Docker Runtime
- Removed all `<regex>` / `std::regex` and legacy unsafe C parser usage (`sscanf`/`atoi`) from hot runtime and serving paths, added `Expected<T, E>` and `[[nodiscard]]` guards, and added pure-CPU ASan/UBSan/LSan + TSan CI (`-DG2M_CPU_ONLY=ON -DG2M_SANITIZER=...`).
- Upgraded the multi-stage Ubuntu 24.04 runtime image (`Dockerfile`) to bundle only minimal SynapseAI 1.24.1 runtime libraries, SCAL firmware, and Gaudi2 RDMA libs with zero PyTorch or compiler toolchain overhead.

---

## 3. Verified Real-Silicon Metrics & Improvements

| Area | Verified Real-Silicon Result |
| :--- | :--- |
| **Production Soak** (`4x HL-225`, `TP4xEP4`, `1M`, `12h30m+`) | `2,230` requests, `5.60M` output tokens, `0` crashes, `0` `code_pool` evictions, `0` idle KV audit violations, `100%` native collective fast path (`0` VA OOB fallbacks, `0` host credit stalls) |
| **ScaleUpArc Native RDMA** (`4c 1M` DeepSeek-V4.1-Flash) | `+125` to `+127` KV frames (`3,855/3,855` ceiling), `+197.5 MiB` free HBM/card (`+265 MiB/card` total) |
| **Downstream Code Quality** (`HumanEval 164`, `T=0.0`) | `160/164` (`97.56%`), `0` `SyntaxError`, `0` `IndentationError` |
| **4c Decode Latency** (50 MHz HW span / verify) | `4K`: `16.79 ms` HW span (`-16.9%` vs `20.21 ms`); `120K`: `20.66 ms` verify (`-16.1%` vs `24.63 ms`) |
| **4c Long-Context Needle** (`4K..120K`, `1M` max seq) | `8/8` PASS; `120K` cold prefill `25.9K–27.7K tok/s` (`+57.8%`) |
| **Multi-Stream Coding-Agent Gate** | Short-request `queue_wait_ms` p95 `7.72 s -> 1.52–1.55 s` (`5.0x–5.1x`); unaligned cache-hit prefill `16.5K tok/s` (`3.1x–3.3x`, `--chunk-active-slice-toks 4096`); Guided fast-accept `>90%` (`100%` valid tool JSON); locked Engram tables `0` `pread` syscalls |
| **Gold Oracle Precision** (`4c 1M`) | `PPL 1.657466` vs BF16 Oracle `1.663207` (`6/6` suites PASS & COVERED) |
| **Memory & Host PMMU Hardening** | 2 MiB THP Host PMMU recovery (`0` 4 KiB fallback stalls) + `/health` collapse telemetry; proportional `PrefixShmPool` saving up to `29.66 GiB` `/dev/shm` RAM |
| **Native HPU Streaming Vision & Video** | `0 B` permanent HBM (`--vision-hpu-mode stream`), `cos >= 0.9989`; `VisionMetaCache` (`16 MiB`); `dlopen` LGPL FFmpeg (`--video-decoder libav`) |

---

## 4. Default Changes & Upgrade Guide from `v2.0.0`

### Behavior & Default Changes
1. **`--comm-backend auto` defaults to `native` (`ScaleUpArc` RDMA)** on 4-card and 8-card DeepSeek-V4.1-Flash and TP4 Mistral 5. Pass `--comm-backend hcl` to force the previous HCCL transport.
2. **8-Card EP8 defaults to FP32 MoE collectives (`--comm-rs-fp32 1`)** across all `ep_size >= 8` topologies to prevent BF16 reduction drift. Pass `--comm-rs-fp32 0` if you explicitly need the BF16 reduction escape hatch; `<=4`-card defaults remain unchanged (`0`).
3. **Adaptive FP8 prefill KV scratch above 256K**: automatically sizes dedicated pre-unpacked FP8 KV scratch to `64 MiB` (`<=256K`) or `256 MiB` (`>256K`) on 8-card or `<=4`-slot configurations, with **`+0 B`** HBM impact on 4-card 1M multi-slot serving.
4. **Proportional `PrefixShmPool` slot planning**: checkpoint slots scale proportionally (`1/12` of effective budget, SIGBUS-safe `/dev/shm` `avail/3` cap) instead of over-allocating up to `8,192` slots, freeing up to `29.66 GiB` of host `/dev/shm` RAM.
5. **Documentation consolidation**: standalone Engram residency and NVMe tiering documentation has been consolidated directly into [`docs/architecture.md`](architecture.md).
6. **Stochastic `temperature=1.0` serving expectations (refs #10)**: `SmartDynK` recalibration and Guided fast-accept recovery double real multi-stream `T=1.0` coding-agent throughput (see [`docs/PROD_FASTPATH_GUIDELINES.md`](PROD_FASTPATH_GUIDELINES.md)); because `T=1.0` is higher-entropy and `T>0` currently verifies logits on host CPU, raw throughput remains below greedy `T=0.0`. Use `--smart-dyn-k fixed1..fixed6` to pin verification depth for reproducible comparisons.

### Recommended Upgrade Actions
- **4-card 1M concurrent serving**: pass `--chunk-active-slice-toks 4096` to keep concurrent unaligned tail prefills on the 4-card SP4 fast path (`16.5K tok/s`).
- **Docker Compose**: rebuild local `v2.1.0` images via `docker compose build` (`gaudirun:latest`, `gaudirun-vision:latest`, `gaudirun-gateway:latest`). Default `docker compose up -d` starts the pure inference engine unchanged; optionally enable the Rust L7 sidecar via `docker compose --profile gateway up -d`.
- **Source builds**: re-run CMake configure (`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`) so the build-freshness git commit stamp (`effective_manifest.git_commit`) and all `258` TPC kernel objects refresh cleanly.

---

## 5. Verification Summary

- **Direct TPC Kernels & ABI**: `258` compiled Gaudi2 TPC VLIW kernels (`3` common + `188` DSV4.1 + `62` Mistral 5 + `5` vision), `0` `LOOKUP*`/`CALC_FP_SPECIAL`, `0` VLM spill regressions, `0` ABI mismatches across `1,909` call sites.
- **Build, Isolation & C++20 Safety**: clean Release build with `0` compiler warnings, `6/6` model-agnostic core static archives verified with `0` leaked model symbols, zero `<regex>` in runtime/serving, and `100%` passing pure-CPU L0 test suite (`ctest -L cpu_l0`) including proportional `/dev/shm` budget and 8-card EP8 control-law unit suites.
- **Rust Gateway & Cross-Language Parity**: `86/86` Cargo tests (`64` unit + `6` integration + `16` E2E), `0` Clippy warnings (`--all-targets -- -D warnings`), `111/111` strictly permissive crate licenses, and `0/250` Rust<->C++ differential fuzzer mismatches on the unified `/v1/radix_digest` v2 canonical keyspace.
