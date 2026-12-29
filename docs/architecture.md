# g2m System Architecture & Model-Onboarding Guide

> **Audience**: Systems engineers, kernel authors, and contributors extending `g2m` to new LLM / VLM architectures on Intel Gaudi2 (HL-225).

---

## 1. Layered Library Architecture

`g2m` enforces a strict, acyclic CMake static-library hierarchy separating the bare-metal Direct-SCAL hardware runtime and serving infrastructure from model-specific execution engines:

```mermaid
graph TB
    subgraph Apps["Application & Serving Binaries"]
        SRV["g2m_server<br/>(OpenAI HTTP/SSE, Continuous Batching,<br/>Graceful /dev/accel Teardown)"]
        TEST["g2m_dsv41_test<br/>(Oracle, Parity, 50 MHz HW Profiler)"]
        DTOOL["g2m_direct_tool / g2m_comm_bench<br/>(MME Capture, GEMM/HCCL Microbench)"]
        ISO["test_runtime_serving_isolation<br/>(Compile & Link Isolation Gate)"]
    end

    subgraph Sidecar["Out-of-Process Multimodal Encoder (0 B HBM)"]
        VIS["g2m_vision_sidecar<br/>(CPU AVX-512 / Remote GPU,<br/>UDS + /dev/shm Zero-Copy, PyAV Video)"]
    end

    subgraph ModelLayer["Layer 3: Model-Specific Engines"]
        DSV["g2m_dsv41<br/>(Dsv41Engine, Dsv41ModelBackend,<br/>DSpark/DFly2 Plans, Engram, Prefill/Decode)"]
        M5["g2m_mistral5<br/>(Mistral5Engine, Mistral5ModelBackend,<br/>GDP + Sparse MQA, MXFP4 MoE, MTP-3)"]
    end

    subgraph ServingLayer["Layer 2: Model-Agnostic Serving, Vision & Text"]
        FE["g2m_server_frontend<br/>(CLI Parser, OpenAI HTTP/SSE Routes,<br/>Health/Metrics, Models Metadata)"]
        SERVING["g2m_serving<br/>(ServingEngine, DpRouter, Supervisor,<br/>IdxPageAllocator, HostKvOffload, PrefixCaches,<br/>HostTableResidency, TinyLFU, UringBatchReader)"]
        VISLIB["g2m_vision<br/>(HPU Pixtral Encoder, Image Decoder,<br/>VisionPipeline, Sidecar Client)"]
        TEXT["g2m_text<br/>(BPE/Tekken Tokenizer, GuidedDecoder PDA FSM,<br/>tool_call_format, Jinja Templates)"]
    end

    subgraph RuntimeLayer["Layer 1: Model-Agnostic Direct-SCAL Runtime & Ops"]
        OPS["g2m_ops<br/>(PlanBuilder, Reusable Op & Activation Builders)"]
        RT["g2m_runtime<br/>(Device/Stream, DirectRuntime, DirectPlan,<br/>DirectDynMmeSet, 50 MHz Tick Profiler,<br/>CommBackend HCL/Native, FastAR, ShmCoord,<br/>SyncAudit, FlightRecorder, CircuitBreaker,<br/>Telemetry: ITL + RoCE NIC Monitor)"]
        TPC["tpc/ (258 Direct TPC VLIW Kernels: 3 common + 188 DSV4.1 + 62 Mistral 5 + 5 vision)<br/>(tpc-clang, 0 VLM Spill Regressions, 0 ABI Mismatch)"]
    end

    SRV --> FE
    SRV --> DSV
    SRV --> M5
    SRV -. "UDS / HTTP" .-> VIS
    TEST --> DSV
    TEST --> TEXT
    DTOOL --> RT
    ISO --> SERVING
    ISO --> TEXT
    DSV --> SERVING
    DSV --> OPS
    DSV --> RT
    M5 --> SERVING
    M5 --> VISLIB
    M5 --> OPS
    M5 --> RT
    FE --> SERVING
    FE --> TEXT
    SERVING --> RT
    VISLIB --> RT
    OPS --> RT
    RT --> TPC
```

### Strict Dependency Invariants

| CMake Target | Scope | Allowed Dependencies | Verification Gate |
| :--- | :--- | :--- | :--- |
| **`g2m_runtime`** | Bare-metal Gaudi2 Direct-SCAL runtime (`src/direct_mme*.cpp`, `src/runtime.cpp`, `src/ep_comm.cpp`, `src/comm/*`, `src/telemetry.cpp`, ...) | SynapseAI, HCL, SCAL, `hl-thunk`, `tpc` objects | `0` `dsv41\|engram\|mistral5` symbols |
| **`g2m_ops`** | Reusable model-agnostic `PlanBuilder` and op-level Direct-SCAL helpers | `g2m_runtime` | `0` `dsv41\|engram\|mistral5` symbols |
| **`g2m_serving`** | Model-agnostic `ServingEngine`, `DpRouterServingBackend`, `serving_supervisor`, KV paging, host offload, Radix+NVMe L2 & `UnifiedRadixPrefixCache`, `HostTableResidency`, `TinyLfuRowCache`, `UringBatchReader`, control laws, `ModelBackend` contract | `g2m_runtime`, `g2m_text` | `0` `dsv41\|engram\|mistral5` symbols |
| **`g2m_vision`** | HPU Pixtral Vision encoder, CPU JPEG/PNG/BMP decoder, `VisionPipeline`, sidecar client | `g2m_runtime`, `g2m_ops` | `0` `dsv41\|engram\|mistral5` symbols |
| **`g2m_text`** | BPE/Tekken v15 tokenizer, Guided JSON/Schema/DSML FSM (`GuidedDecoder`), Jinja chat renderer | `third_party/llama`, `nlohmann/json` | `0` `dsv41\|engram\|mistral5` or SynapseAI symbols |
| **`g2m_server_frontend`** | Unified CLI parser (`g2m_server_cli.cpp`), OpenAI HTTP/SSE routes (`g2m_server_routes.cpp`), `/health`, `/metrics`, `/v1/models`, `GET /v1/radix_digest` (v2 canonical keyspace) | `g2m_serving`, `g2m_text` | `0` `dsv41\|engram\|mistral5` symbols |
| **`g2m_dsv41`** | DeepSeek-V4.1-Flash engine, DSpark/DFly2 plans, Engram, `Dsv41ModelBackend` | `g2m_serving`, `g2m_ops`, `g2m_runtime` | Full Oracle / PPL / BatchInv / HBM gates |
| **`g2m_mistral5`** | Mistral 5 / NemoChonk-Nano-95B engine, GDP + Sparse MQA, MXFP4 MoE, MTP-3, `Mistral5ModelBackend` | `g2m_serving`, `g2m_vision`, `g2m_ops`, `g2m_runtime` | Full `L2 23/23` + `256K` Needle + HPU Vision parity |
| **`g2m_core`** | Convenience `INTERFACE` umbrella linking `g2m_dsv41` | `g2m_dsv41`, `g2m_serving`, `g2m_runtime` | Used by `g2m_server` and `g2m_dsv41_test` |

The automated isolation guard `python3 tools/check_layer_isolation.py --build-dir build --self-test` verifies all **6 core static archives** (`libg2m_runtime.a`, `libg2m_ops.a`, `libg2m_serving.a`, `libg2m_vision.a`, `libg2m_text.a`, `libg2m_server_frontend.a`) contain **zero** `dsv41`, `engram`, or `mistral5` symbols, and `test_runtime_serving_isolation` links strictly without model libraries.

The optional standalone Rust/Axum gateway in [`gateway/`](../gateway/README.md) is an out-of-process L7 sidecar with zero CMake or C++ linkage (`#![forbid(unsafe_code)]`); it consumes `GET /v1/radix_digest` (v2 canonical keyspace) and can be omitted for direct `g2m_server` deployments.

---

## 2. Direct-SCAL Execution Model (`g2m_runtime`)

Traditional PyTorch/vLLM stacks on Gaudi2 route execution through dynamic Synapse graph compilation, incurring high host dispatch overhead and recipe cache jitter. `g2m_runtime` bypasses graph compilation on the hot path by submitting pre-compiled **Engine Command Buffers (ECBs)** directly into Synapse's **SCAL** command rings:

1. **Modular Direct-SCAL Core**:
   - `src/direct_mme.cpp`: `MmeTemplate` descriptor parser/synthesizer, `DirectRuntime` SCAL ring management, PDMA scatter/gather transfers, TPC ELF `.text` loader, and the 50 MHz HW tick profiler.
   - `src/direct_mme_emit.cpp`: `DirectPlan` & `DirectDynMmeSet` MME/TPC descriptor emitters, address/SRF patch tables, and ECB preparation.
   - `src/direct_mme_submit.cpp`: Tier-2 async submission pipelines — SM2↔SM3 LongSO hardware chaining overlapping MME/TPC compute with HCCL `AllGather` / `ReduceScatter` / `AllReduce`, PDMA fence-63 pipelines, and coalesced descriptor patch uploads.
2. **Zero-Rebuild Static Plans + Dynamic Patching**:
   - Compute graphs for decode buckets (`C1`, `B=1,2,4,8,16,32`) and prefill chunks are assembled once into `DirectPlan` ECBs residing in SCAL `hbm_shared` (`code_pool`).
   - Per-step position/address updates mutate only a few bytes in host shadow buffers and stream via batched PDMA (`flush_patches_and_upload`), achieving sub-50 µs host launch overhead.
3. **48 MiB On-Chip SRAM Ping-Pong & Dual-MME Balance**:
   - `include/g2m/sram_layout.hpp` statically audits all 48 MiB SRAM partitions (MME attention, BF16/FP8 dense projections, `4e`/`8e` MoE weight ping-pong).
   - Balanced Dual-MME (`MME0 || MME1`, `trans_b=true`) eliminates MoE straggler skew across 8 cards (reducing 40-layer MoE `max-of-8` skew by `-94.3%`, from `1.565 ms` to `0.089 ms`).
4. **Tier-2 Hardware Chaining (`EpCommunicator` + `DirectRuntime`)**:
   - Compute streams signal HCCL via LongSO monitors without CPU round-trips (`submit_overlap_then_join_hcl`, `submit_chain_route_rx_gather_sh`), overlapping shared-expert / attention compute directly against RoCEv2 collective transport.
5. **50 MHz On-Chip HW Tick Profiler**:
   - Injects zero-fence `PACKET_MSG_LONG` hardware timestamp writes (`50 MHz` = `20 ns/tick`) directly into ECBs (`DirectRuntime::enable_device_tick_profiler`).
   - Produces per-stage, per-rank Gantt breakdowns across all 8 cards with `< 1%` ratio distortion vs. unprofiled `prof=0` execution.

---

## 3. HBM & SCAL `code_pool` Conservation Design

Intel Gaudi2 HL-225 exposes `94.9687 GiB` usable HBM per card and a fixed `256 MiB` SCAL `hbm_shared` region (`85.00 MiB` hard cap for `code_pool` ECBs). `g2m` enforces strict conservation invariants:

- **Unified 544 KiB Elastic Page Pool (`IdxPageAllocator`, `include/g2m/kv_pages.hpp`)**:
  - Allocates 544 KiB frames (`512 KiB` data + `32 KiB` scales, 256B aligned) via a lowest-bit bitset (`std::countr_zero`) under the Gaudi2 32-bit AGU ceiling (`<= 3,855` frames per single bank `< 2 GiB`).
  - Supports elastic high-end tail borrowing (`SoloRegion` & `PrefillStage`), Copy-on-Write shared prefix page references, and four-state **Lazy Parking** (`Active / Parked / PendingEvict / Free`) to reuse HBM across multi-turn conversations.
- **Host RAM KV Offload (`HostKvOffload`, `src/host_kv_offload.cpp`)**:
  - Keeps hot decode rows (`R_dec`) resident in HBM while streaming cold compressed KV rows (`V41-FP4`, `288 B/row`) from NUMA-pinned host RAM over PCIe PDMA on demand, guarded by `PcieBackpressureController` (CL-2).
- **Constant-T Folding & `CodePoolHysteresis` (`include/g2m/phase4a_control_laws.hpp`)**:
  - Rather than compiling distinct verify plans for every `(B_local, K)` pair, physical bucket shrinking folds `(B_local, K)` onto existing resident `(B_plan, 6)` plans (`B=16, K=3 -> B_plan=8`, `B=16, K=1 -> B_plan=4`).
  - Cross-rank live residency bitmasks (`dp_plan_residency_mask()`) and compact 16-tile `K!=6` indexer segments keep `code_pool` strictly below `75–85 MiB` with **`ev = 0`** across `4K -> 16K -> 120K -> 1M` workloads.
  - On the reference 4-card `1M C64 AUTO` profile, `synapse_free_bytes` is conserved byte-exactly at **`1,644,550,176 B (+0 B)`** (and `ScaleUpArc` native RDMA frees an additional `+125–127` KV frames up to the `3,855` 32-bit AGU ceiling plus `+197.5 MiB` spare HBM per card).

---

## 4. Serving Subsystems (`g2m_serving` + `g2m_text` + `g2m_server`)

### 4.1 Modular `g2m_server` Decomposition

| Translation Unit | Responsibility |
| :--- | :--- |
| `apps/g2m_server.cpp` | Multi-rank fork/bootstrap, SHM/RPC lifecycle, async-signal-safe `SIGINT`/`SIGTERM` self-pipe & bounded `/dev/accel` graceful teardown (`--shutdown-timeout-sec`) |
| `apps/g2m_server_cli.cpp` | CLI flag parsing & validation (`0` net new `G2M_*` env vars), chat/VL template helpers, per-rank HBM telemetry publish |
| `apps/g2m_server_routes.cpp` | OpenAI HTTP/SSE routes (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `GET /v1/radix_digest` v2 canonical keyspace), capability metadata (served name, context / default token limits, input & output modalities, prompt-caching / function-calling / reasoning / speculative-decoding flags, sampling defaults via the model-agnostic `include/g2m/models_metadata.hpp`), pre-routing `429` admission guard (`Retry-After: 1`), drain guard (`503`), constant-time Bearer auth, `X-Request-Id` echo, independent `GET /ready` (`180s` stall probe), structured `/health`, and Prometheus `/metrics` |
| `src/serving_cluster_*.cpp` (`g2m_serving`, 12 `<=800`-LOC modules) | Modular continuous-batching scheduler (`core.hpp`, `loop`, `delivery`, `prefix`, `park`, `admit`, `pf_wave`, `pf_launch`, `hol_bypass`, `ap`, `oom_c1`, `dp_step`) driven by Layer-2 SHM `StepFrame` (`include/g2m/step_frame.hpp`) and pure control-plane laws (`include/g2m/serving_control_plane.hpp`: `AdmissionWatermark`, `OomPreemptionPolicy`, `PrefixWarQueue`, `DpSkewCounters`) |
| `apps/g2m_server_rpc.cpp` | Collective multi-rank RPC dispatch, DSpark/DFly2 stochastic Eq.11 verification, Prompt Lookup trees, and Guided FSM logit hooks |

### 4.2 NVMe L2 Zero-Conversion Prefix Persistence (`PrefixRadixDir` + `PrefixDiskStore`)

- Stores raw device-native `V41-FP4` KV blocks (`288 B/row`) and SWA checkpoints directly on local NVMe with **zero CPU format conversion**, IEEE CRC32 checksums, a 128-bit model/topology fingerprint, and SHA-256 multimodal image salt (`mm_salt`) isolation.
- On restart (`RAM L1 = 0`), lazy metadata indexing registers checkpoints in milliseconds without preloading bytes; matching requests stream blocks via parallel `mmap` + 8-rank PDMA restore (`100K` prompt cold `6.64 s` -> **`0.288 s`, `23.1×`** speedup, 100% greedy bit-exact).

### 4.3 Smart Dynamic-N (`SmartDynKController`) & Prompt Lookup Trees

- **Smart Dynamic-N (`--smart-dyn-k auto`)**: Tracks unbiased right-censored acceptance rates (`DynKSlotTracker`) fused with `mtp2.conf` and per-bucket timing EMAs to select optimal physical verify depth `K in {1, 3, 6}` (with `tree6` on `8cB B in {4, 8}`), physically shrinking dense GEMM, attention, indexer, MoE, and HCCL buckets (`+44.9%` steady-state TPS and `-36.6%` ITL P50 on `8cB C=128 high-entropy`).
- **Prompt Lookup Dynamic Trees (`--prompt-lookup 1`)**: Merges suffix n-gram matches from both the current stream and `SharedPrefixLookupPool` directly into `SpecTreeTopology` (`N=6/8/12`) with adaptive backoff (`PromptLookupAdaptiveGate`), boosting code editing & RAG on 8-card interactive serving from `~332 tok/s` to **`544–568 tok/s` (`1.64–1.71×`)** with 100% exact greedy parity.

### 4.4 Zero-Slowdown Guided JSON / Schema / DSML FSM (`GuidedDecoder`)

- Pre-builds a CoW-shared `GuidedVocabIndex` (~6.9 MiB host RAM, **`+0 B` HBM**) once before `fork()`.
- During speculative verification, greedy tokens undergo an O(1) bitset fast-path check (`~0.37 µs/tok`, **99.66% zero-D2H fast-accept rate**); full logit D2H + bitmask projection triggers **only** on the rare grammar violation (typically Token 0), backed by an async HPU-shadow mask prefetcher. Unconstrained requests pay **`0.00%`** overhead.

### 4.5 Zero-HBM Multimodal Vision & Video Sidecar (`g2m_vision_sidecar`)

- Decouples the 926 MiB vision tower into an out-of-process worker pool (`tools/vision_sidecar/`) running on dual-socket Xeon AVX-512 (or optional remote GPU with automatic failover to local UDS), preserving **`+0 B` HBM** on text-only deployments and only `60 KiB` (`bias_vl.bin`) when vision is enabled.
- Exchanges BF16 visual token spans over `/dev/shm` zero-copy leases with dead-PID orphan reclamation, SHA-256 LRU caching, pure in-memory PyAV video scene-cut extraction (`15s / 60s / 5min`, `0` temp files), and strict SSRF / pixel-bomb / placeholder-injection defenses.

### 4.6 7×24 Production Telemetry & `/dev/accel` Graceful Teardown

- **Telemetry (`include/g2m/telemetry.hpp`, `src/telemetry.cpp`)**:
  - **Per-Rank HBM Breakdown**: Exposes per-rank `synapse_free_bytes`, `code_pool_used_bytes`, `code_pool_cap_bytes`, `code_pool_evictions`, and `kv_pool_utilization` on `/health` and `/metrics`.
  - **Rolling ITL Quantiles**: `RollingItlTracker` records inter-delivery latency off the HPU hot path (in `delivery_thread`), reporting exact `itl_p50_ms`, `itl_p95_ms`, `itl_p99_ms`, `itl_max_ms`.
  - **RoCE / HBL NIC Health**: `RoceHealthMonitor` runs a non-blocking background sysfs scanner (`>= 2.5 s` interval; **0 µs** on inference hot path) over `/sys/class/infiniband/hbl_*/ports/*/hw_counters/{cw_uncorrect_accum,cw_corrected_accum,pcs_link_toggles}`, reporting startup baseline, current totals, deltas (`roce_uncorrectable_delta`), and `roce_degraded`. Gracefully reports `"available": false` when sysfs is absent.
- **Graceful `/dev/accel` Teardown**:
  - Async-signal-safe `SIGINT`/`SIGTERM` self-pipe (`pipe2(O_NONBLOCK | O_CLOEXEC)`) on Rank 0 drains HTTP (`503` to new requests), wakes/aborts in-flight active/prefill/queued waiters, stops the scheduler cleanly, signals graceful shutdown across worker ranks via SHM `StepFrame`, and unwinds `Dsv41Engine` / `DirectRuntime` / Synapse destructors cleanly so all HL-225 cards return to `768 MiB, 0%` with zero zombie `/dev/accel/accel*` handles. Master enforces `--shutdown-timeout-sec` (default `30s`) before escalating by PID only if a worker wedges.

### 4.7 Layer-2 Host Table Residency, Tiered Row Cache & `io_uring` Batch Reader

`g2m_serving` provides three model-agnostic host I/O primitives (zero SynapseAI dependency, zero model names, zero new `G2M_*` env vars):

- **`HostTableResidency`** (`include/g2m/host_table_residency.hpp`, `src/host_table_residency.cpp`): keeps read-only file-backed host tables resident in RAM via non-redundant sequential buffered prewarm, coarse-grained `mlock()`, and a `mincore()` residency watchdog (`kPrewarm` / `kMlock` / `kMlockStrict` / `kAuto` / `kOff`), reusing the locks of an already-running keeper process detected through `/proc/<pid>/maps` + `smaps`.
- **`TinyLfuRowCache`** (`include/g2m/tinylfu_row_cache.hpp`, `src/tinylfu_row_cache.cpp`): 64-shard bounded row cache pairing a 4-lane 4-bit Count-Min Sketch with a full-tag 2-bit Witness and bounded Clock eviction; the flat layout supports `MAP_SHARED` cross-process sharing across forked workers, and the batched `lookup_batch` / `admit_batch` API performs zero I/O while holding a shard lock.
- **`UringBatchReader`** (`include/g2m/uring_batch_reader.hpp`, `src/uring_batch_reader.cpp`): dependency-free Linux `io_uring` batch reader (raw syscalls, no `liburing`) with `O_DIRECT` bounce buffers, registered files/buffers, offset-sorted worker fan-out for large batches, and automatic graceful fallback to `pread()`.

The standalone CPU-only tools (`bench_engram_io`, `g2m_pack_engram`, `g2m_engram_keeper`) and L0 tests (`test_host_table_residency`, `test_tinylfu_row_cache`, `test_uring_batch_reader`, `test_engram_pack_and_avx512`, `test_engram_tiered`) link only `Threads::Threads rt` — never `g2m_serving` or SynapseAI — so they build and run on any Linux host.

---

## 5. Adding a New Model Backend (e.g., Qwen / GLM / DeepSeek-V5) in 3–5 Days

Because `g2m_runtime`, `g2m_serving`, and `g2m_text` contain **zero** DeepSeek-V4.1 dependencies, onboarding a new model family follows a concrete 5-step playbook:

### Day 1 — Weight Format, MME Templates & Model Library Skeleton
1. Create a new CMake static library target (e.g., `g2m_qwen3`) in `CMakeLists.txt` linking `PUBLIC g2m_serving g2m_runtime`.
2. Reuse `src/weights.cpp` (`O_RDONLY + MAP_PRIVATE` packed `.g2w` loader) and write a lightweight packing script in `tools/pack_<model>_g2w.py`.
3. Capture any new GEMM MME shapes using `g2m_direct_tool capture` and verify bit-exactness with `g2m_direct_tool gemmtest` (`--mme-desc ./mme_descs`).

### Day 2 — Model-Specific TPC Kernels & SRAM Audit
1. Reuse existing generic TPC primitives (RMSNorm, RoPE, SwiGLU, FP8 quant/dequant, ArgMax, Paged KV) or add new kernels in `tpc/kernels/` registered in `tpc/CMakeLists.txt`.
2. Register SRAM buffer partitions in `include/g2m/sram_layout.hpp` and add static layout assertions in `tools/test_sram_layout.cpp`.
3. Validate with:
   ```bash
   python3 tools/check_tpc_abi.py
   bash tools/check_direct_kernels.sh build/tpc
   ```

### Day 3 — Engine Implementation & `ModelBackend` Contract
1. Implement your concrete engine class (`<Model>Engine`) on top of `DirectRuntime`, `DirectPlan`, `EpCommunicator`, `IdxPageAllocator`, and `HostKvOffload`.
2. Implement a thin adapter inheriting from **`g2m::ModelBackend`** (`include/g2m/model_backend.hpp`), matching `include/g2m/dsv41_backend.hpp` / `src/dsv41_backend.cpp`:
   ```cpp
   class QwenModelBackend final : public g2m::ModelBackend {
   public:
       const g2m::ModelCapabilities& capabilities() const noexcept override;
       g2m::HbmBudgetSnapshot hbm_budget_snapshot() const override;
       g2m::DecodeStepResult decode_step(const g2m::DecodeStepRequest& req) override;
       void release_slot(int slot) override;
       void shutdown() override;
   };
   ```
   Keep hot-path QMAN execution devirtualized inside `<Model>Engine` (zero virtual-call overhead inside layer loops).

### Day 4 — Serving Integration (Radix+NVMe L2, Guided FSM, Speculation)
1. Wire `PrefixKvLayout` + `PrefixHash128` model fingerprinting so `PrefixRadixDir` and `PrefixDiskStore` (NVMe L2) work automatically.
2. Reuse `g2m_text` (`Tokenizer`, `GuidedVocabIndex`, `GuidedDecoder`, `tool_call_format.hpp`) and `g2m_serving` (`SmartDynKController`, `SpecTreeAdaptiveController`, `PromptLookupDrafter`, `VisionSidecarClient`) with zero re-implementation.
3. Add a model-specific chat codec header alongside `include/g2m/dsv41_chat_codec.hpp` if the model uses a different tool-call wire format.

### Day 5 — Numerical Parity & 50 MHz HW Profiling Sign-Off
1. Run BF16 Golden Oracle logit comparison (`cos >= 0.995` / exact greedy argmax) and 6-digit PPL parity (`tools/eval_ppl_logprob.py`).
2. Run `test_runtime_serving_isolation`, `check_layer_isolation.py --build-dir build --self-test`, `check_static_guards.py` (`0` new `G2M_*` env vars), `check_sync_manager.py`, and `check_oss_hygiene.py`.
3. Capture a 50 MHz HW tick Gantt profile across target `(B_local, ctx_len)` buckets to prune idle gaps and tune `SmartDynKController` cost tables (`include/g2m/phase4a_control_laws.hpp`).

---

## 6. Complete `g2m_server` CLI Reference

All options accepted by `apps/g2m_server_cli.cpp` (unknown or malformed arguments fail closed with exit code `2`):

### Core Paths & Topology
| Flag | Values / Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `--arch` | `auto\|dsv41\|mistral5` | `auto` | Auto-detects `mistral5` from `tekken.json` or `G2EW0001` `.g2w` magic, else `dsv41`. |
| `--help`, `-h` | Boolean flag | Off | Print CLI usage summary and exit `0`. |
| `--modules` | Comma-separated int list (`[0..63]`, unique) | `0,1,2,3,4,5,6,7` | Gaudi2 module IDs to bind (`1..8` cards). |
| `--ckpt` | Directory path | Model default | Checkpoint directory containing tokenizer and model config. |
| `--weights` | Directory or `.g2w` file path | Model default | Packed `.g2w` weight shards (DSV4.1) or single `.g2w` file (Mistral 5). |
| `--engram-meta` | File path | Model default | DSV4.1 Engram lookup metadata binary (`G2EM0001`). |
| `--mme-desc`, `--mme-desc-dir` | Directory path | `./mme_descs` | Captured SynapseAI MME descriptor directory. |
| `--scal-cfg` | File path | Auto-discovered | SCAL config JSON (`tools/scal-g2m.json`). |
| `--tpc-dir` | Directory path | Auto-discovered | Compiled Gaudi2 TPC `.o` directory (258 objects). |
| `--sram-code-pool-kb` | Integer `[0..2560]` | `0` | On-chip SRAM TPC code pool budget in KiB (e.g. `2560` with `tools/scal-g2m-sram-code.json`). |
| `--hcl-fp32` | Boolean flag | Off | Legacy alias for `--comm-rs-fp32 1` (FP32 MoE collectives). |
| `--comm-rs-fp32` | `0\|1` | `1` on 8-card EP8; `0` on `<=4`-card | Orthogonal FP32 MoE ReduceScatter/AllReduce collectives (pass `0` to explicitly opt out on 8-card EP8). |
| `--comm-backend` | `auto\|native\|native-arc\|native-host\|hcl` | `auto` | Collective transport backend (`auto` selects `native` ScaleUpArc RDMA on both 4-card and 8-card DSV4.1 and TP4 Mistral 5; explicit `native`/`hcl` overrides preserved). |
| `--tp-size` | Integer `0, 1, 2, 4` | `0` (auto) | Dense TP degree override (`0` auto-selects topology default). |
| `--ep8-dyn-replicas` | Integer `[-1..16]` (`-1,0,4,8`) | `-1` (auto) | Dynamic hot-expert replica count on 8-card EP8 (DSV4.1). |
| `--pf-hilo-mask` | Integer `[0..63]` | `15` | Prefill selective HiLo bitmask for FP8 Dense projections (DSV4.1). |
| `--pf-w2-1pass` | `0\|1` | `0` | Prefill MoE W2 single-pass FP8 toggle (DSV4.1). |

### Host Table Residency & Tiered NVMe Cache (DSV4.1 Engram)
| Flag | Values / Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `--engram-pack` | File path | Empty | Compact single-file `G2EP0001` Engram archive (256B FP8 E4M3FN + 8B E8M0 = 264B/row). |
| `--engram-residency` | `auto\|off\|prewarm\|mlock\|mlock-strict` | `auto` | Host RAM residency & watchdog protection policy. |
| `--engram-residency-reserve-gb` | Integer `>= 0` | `32` | Reserved host RAM headroom in GiB. |
| `--engram-min-residency` | Float `[0.0, 1.0]` | `0.95` | Background `mincore()` watchdog rewarm threshold. |
| `--engram-cache-gb` | Float `>= 0.0` | `0.0` | Tiered `TinyLfuRowCache` total host RAM budget in GiB (Scenario B). |
| `--engram-cache-share` | `0\|1` | `1` | Share tiered row cache across ranks via `MAP_SHARED`. |
| `--engram-io-engine` | `auto\|uring\|pread` | `auto` | NVMe batch reader engine. |
| `--engram-direct-io` | `auto\|on\|off` | `auto` | `O_DIRECT` mode for NVMe Engram reads. |
| `--engram-io-qd` | Integer `[0..256]` | `0` (auto) | Per-worker `io_uring` queue depth (`0` auto-aligns to NVMe queue depth). |

### Serving, Context & Request Guardrails
| Flag | Values / Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `--host` | Bind address | `0.0.0.0` | HTTP listen address. |
| `--port` | Integer `[1..65535]` | `8080` | HTTP listen port. |
| `--model-name` | String | Model default | Served OpenAI model ID in `/v1/models` and responses. |
| `--api-key` | String | Empty (`G2M_API_KEY`) | Optional HTTP Bearer API key. |
| `--profile` | `interactive\|throughput` | `interactive` | Topology profile (`DP2xTP4` vs `DP8xEP8` on 8c DSV4.1; `TP4` vs `DP4` on 4c Mistral 5). |
| `--max-seq-len` | Integer `[1..1048576]` | `32768` | Maximum context window length in tokens. |
| `--max-prefill` | Integer `[1..65536]` | `256` | Non-SP4 prefill chunk cap. |
| `--max-slots` | Integer `[1..64]` | Backend default | Maximum concurrent active slots per DP rank. |
| `--max-queue` | Integer `>= 0` | `64` | Maximum pending HTTP requests in queue before HTTP 429. |
| `--default-max-tokens` | Integer `[1..1048576]` | `32768` | Default completion token cap when omitted in request. |
| `--keepalive-sec` | Integer `[0..86400]` | `10` | SSE keepalive comment interval (`0` disables). |
| `--coalesce-ms` | Integer `[0..60000]` | `2` | Scheduler batch coalescing window in milliseconds. |
| `--chunk-active-slice-toks` | Integer `>= 0` | `0` (auto) | Active prefill chunk slice cap for anti-stall interleaving. |
| `--prefill-bypass-max-delta` | Integer `>= 0` | `512` | Max uncached tokens for `active_prefill` HoL bypass (`0` disables). |
| `--prefill-aging-sec` | Integer `>= 0` | `15` | SRPT anti-starvation aging threshold in seconds. |
| `--prefill-bypass-quota` | Integer `>= 0` | `4` | Max short HoL bypasses per `active_prefill` slice. |
| `--hybrid-batch` | `auto\|0\|1` | `auto` | Hybrid fused decode+prefill step (`auto`: `1` on 8c DP8 interactive, `0` on throughput/4c). |
| `--max-decompress-mb` | Integer `[1..512]` | `64` | HTTP request payload / `gzip` / `zstd` decompression cap. |

### Speculative Decoding & Guided Output
| Flag | Values / Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `--drafter` | `none\|dspark\|dfly2` | `dspark` | Speculative drafter selector. |
| `--dspark` / `--no-dspark` | Boolean flags | Enabled | Enable or disable built-in speculative drafter (DSpark / MTP-3). |
| `--dfly2-dir` | Directory path | Empty | External DFly2 drafter weight directory. |
| `--dfly2-topk` | Integer `[1..64]` | `3` | External drafter top-k candidates. |
| `--smart-dyn-k` | `auto\|off\|fixed1..fixed6` | `auto` | Adaptive physical bucket shrinking controller (DSV4.1). |
| `--c1-tree-mode` | `auto\|n6\|n8\|n12\|fixed6\|fixed8\|fixed12` | `auto` | Single-stream speculative tree mode (DSV4.1). |
| `--fb128-mode` | `auto\|f2` | `auto` | Folded high-concurrency bucket mode (DSV4.1). |
| `--prompt-lookup` | `0\|1` | `1` | Suffix-matching Prompt Lookup acceleration. |
| `--guided-decoding` | `0\|1` | `1` | Guided JSON / JSON Schema / DSML tool-call FSM. |
| `--m5-draft-vocab-limit` | Integer `>= 0` | `0` | MTP draft FP8 `lm_head` vocab prefix limit (`0` = full vocab, Mistral 5). |

### KV Cache & Prefix Reuse
| Flag | Values / Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `--kv-paged` | `0\|1` | Auto | Paged KV + host-RAM offload toggle (DSV4.1). |
| `--host-kv-hbm-rows` | Power-of-2 integer `>= 1024` | Auto | Per-slot hot HBM decode window rows (DSV4.1). |
| `--kv-trace` | File path | Empty | Diagnostic KV allocator trace output file. |
| `--prefix-cache-mb` | Integer `>= 0` | `32768` | In-RAM `/dev/shm` or PCIe radix prefix cache budget in MiB (`0` disables); `PrefixShmPool` caps checkpoint slots proportionally (`1/12` budget share, SIGBUS-safe `/dev/shm` cap) instead of over-allocating `8,192` slots. |
| `--prefix-shm-name` | POSIX SHM name | Auto | POSIX shared memory segment name for prefix cache. |
| `--prefix-peer-shm` | POSIX SHM name (repeatable) | None | Mount peer read-only prefix SHM segment. |
| `--no-prefix-peer-auto` | Boolean flag | Off | Disable automatic peer SHM discovery. |
| `--prefix-disk-dir` | Directory path | Empty | Persistent NVMe L2 prefix cache directory. |
| `--prefix-disk-max-mb` | Integer `>= 0` | `16384` | Max NVMe L2 prefix cache size in MiB. |
| `--prefix-disk-async` | `0\|1` | `1` | Async background NVMe L2 persistence writes. |
| `--prefix-disk-io-threads` | Integer `[1..16]` | `4` | NVMe L2 I/O thread count. |
| `--prefix-disk-fp-salt` | String | Empty | Additional model-fingerprint salt for prefix disk cache isolation. |
| `--prefix-async-snapshot` | `0\|1` | `1` | Offload prefix snapshot checksum and NVMe finalization off the decode loop. |
| `--prefix-think-snapshot` | `auto\|always\|off` | `auto` | Mid-decode `</think>` prefix snapshot policy. |
| `--prefix-post-decode-snapshot` | `0\|1` | `1` | Capture post-decode prefix snapshots on stream completion. |

### Multimodal Vision, Reliability & Shutdown
| Flag | Values / Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `--vision-endpoint` | `unix:///...`, `http://...`, or `hpu[:///path]` | Empty | Vision sidecar URL or on-HPU vision bundle path. |
| `--vision-fallback-endpoint` | Endpoint URL | Empty | Automatic fallback vision sidecar endpoint. |
| `--vision-hpu-mode` | `auto\|resident\|stream` | `auto` | On-HPU vision memory mode (DeepSeek-V4.1; `stream` keeps permanent HBM overhead at `0 B`). |
| `--vision-meta-cache-mb` | Integer `>= 0` | `16` | Vision metadata cache budget in MiB (`0` disables). |
| `--video-decoder` | `auto\|libav\|pyav` | `auto` | Video decoding backend (DeepSeek-V4.1; `libav` dynamically loads LGPL FFmpeg via `dlopen` and rejects GPL builds). |
| `--bias-vl` | File path | Auto | Optional DSV4.1 vision routing bias file (`bias_vl.bin`). |
| `--vision-timeout-ms` | Integer `[500..3600000]` | `180000` | Vision encode timeout in milliseconds. |
| `--flight-recorder` | File path | Empty | Flight recorder ring-buffer dump path. |
| `--circuit-breaker` | Boolean flag | Off | Enable degeneration repetition-loop circuit breaker. |
| `--cb-max-cycles` | Integer `>= 0` | `3` | Circuit breaker max repetition cycles. |
| `--cb-min-span` | Integer `>= 1` | `32` | Circuit breaker minimum span tokens. |
| `--cb-max-nudges` | Integer `>= 0` | `0` | Circuit breaker max nudges before stop. |
| `--cb-snapshot` | File path | Empty | Circuit breaker snapshot dump path. |
| `--shutdown-timeout-sec` | Integer `[1..120]` | `30` | Bounded graceful `/dev/accel` teardown timeout in seconds. |
| `--roce-sysfs-dir` | Directory path | `/sys/class/infiniband` | InfiniBand / RoCEv2 sysfs root for NIC health telemetry. |
| `--server-role` | `prod\|bench\|staging` | `prod` | Server telemetry role exposed in `/health` for benchmark/production isolation. |
